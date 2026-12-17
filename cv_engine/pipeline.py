"""Shared CV pipeline, evidence rules, and durable job state for CLI and web callers."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

from . import config
from .artifacts import get_artifact_file, load_manifest, publish_revision
from .ats import extract_jd_keywords, score_cv_against_jd
from .budget import JobBudget, reset_job_budget, set_job_budget
from .diagnostics import format_safe_error, job_diagnostics
from .formatter import PDFConversionError, PDFDependencyMissingError, docx_to_pdf, md_to_docx
from .limits import validate_pdf_limits, IngestionError
from .intake import assess_inputs, generate_questionnaire, parse_questionnaire_answers, parse_questionnaire_fields
from .parsers import (
    MultipleCandidateCVError,
    find_cv_candidates,
    parse_certificates,
    parse_certificates_with_provenance,
    parse_images,
    parse_images_with_provenance,
    parse_job_description,
    parse_job_description_with_provenance,
    parse_new_experiences,
    parse_new_experiences_with_provenance,
    parse_old_cv,
    parse_old_cv_with_provenance,
    resolve_cv_file,
)
from .provenance import (
    ExtractionMethod,
    ProvenanceIntegrityError,
    SourceCoordinates,
    SourceRecord,
    SourceRole,
    compute_content_hash,
    compute_draft_revision,
    compute_source_revision,
    deserialize_records,
    generate_record_id,
    is_candidate_evidence,
    is_jd_field,
    is_preference_field,
    serialize_records,
)
from .researcher import search_company
from .review import enforce_review_holds, read_review_history, reviewed_source_records
from .language import questionnaire_entry
from .rewriter import (
    _check_fatal_structural_issues,
    generate_gap_analysis,
    get_fatal_structural_issues,
    get_last_structural_issues,
    get_last_telemetry,
    rewrite_cv,
)
from .state import (
    CorruptStateError,
    InvalidStateTransitionError,
    JobState,
    SharedStorageLockError,
    StateError,
    StorageDirectoryLock,
    load_or_quarantine_state,
)
from .verifier import generate_verification_report_md, verify_cv

# Preserve imports used by the original CLI/library entry points.
__all__ = ["JobState", "run_pipeline", "MultipleCandidateCVError", "find_cv_candidates", "parse_images", "parse_job_description",
           "CorruptStateError", "InvalidStateTransitionError", "SharedStorageLockError", "StateError", "StorageDirectoryLock", "load_or_quarantine_state"]



def apply_questionnaire_job_description(jd_text: str, answers_path: Path) -> str:
    """Add only the explicitly mapped JD response to the target role context."""
    fields = parse_questionnaire_fields(answers_path)
    jd_answer = ""
    for k, v in fields.items():
        if is_jd_field(k):
            jd_answer = v
            break
    if not jd_answer:
        jd_answer = fields.get("Job description provided", "")
    return "\n\n".join(part for part in (jd_text, jd_answer) if part)


def build_source_evidence(
    old_cv_text: str,
    candidate_answers: str,
    new_experiences: str,
    certificates: list[str],
) -> str:
    """Build the immutable candidate-evidence snapshot used by the verifier."""
    return "\n\n".join(
        part for part in [old_cv_text, candidate_answers, new_experiences, *certificates] if part
    )


def _job_config(options: dict, submitted_key: str):
    """Build a request-scoped config without mixing an untrusted URL and an env key."""
    job_cfg = config.EngineConfig.from_env()
    job_cfg.llm_provider = options.get("provider", job_cfg.llm_provider)
    if submitted_key:
        job_cfg.openai_api_key = submitted_key
        job_cfg.custom_api_key = submitted_key
        job_cfg.gemini_api_key = submitted_key
        job_cfg.anthropic_api_key = submitted_key
    if options.get("base_url"):
        if not submitted_key:
            raise ValueError("Refusing to send a server-configured key to a caller-supplied endpoint.")
        job_cfg.openai_base_url = options["base_url"]
        job_cfg.custom_base_url = options["base_url"]
    if options.get("model"):
        job_cfg.set_model_for_provider(options["model"], options.get("provider"))
    if options.get("tone"):
        job_cfg.cv_tone = options["tone"]
    if "overall_timeout" in options and options["overall_timeout"] is not None:
        job_cfg.overall_timeout = float(options["overall_timeout"])
    if "max_retries" in options and options["max_retries"] is not None:
        job_cfg.max_retries = int(options["max_retries"])
    if "max_ocr_calls" in options and options["max_ocr_calls"] is not None:
        job_cfg.max_ocr_calls = int(options["max_ocr_calls"])
    config.apply_output_options(job_cfg, options)
    config.validate_runtime_settings(job_cfg)
    return job_cfg


def _remove_cv_deliverables(output_dir: Path) -> None:
    for filename in ("cv_tailored.md", "cv_tailored.docx", "cv_tailored.pdf", "gap_analysis.md"):
        (output_dir / filename).unlink(missing_ok=True)


def _claim_to_dict(claim) -> dict:
    return {
        "category": claim.category,
        "value": claim.value,
        "line_number": getattr(claim, "line_number", 0),
        "status": claim.status,
        "confidence": claim.confidence,
        "source_match": claim.source_match,
        "verified": claim.verified,
        "source_record_id": getattr(claim, "source_record_id", ""),
        "source_file": getattr(claim, "source_file", ""),
        "source_location": getattr(claim, "source_location", ""),
        "is_suggestion": getattr(claim, "is_suggestion", False),
        "is_machine_extracted": getattr(claim, "is_machine_extracted", False),
        "reason": getattr(claim, "reason", ""),
        "claim_context": getattr(claim, "claim_context", {}),
    }


def reset_attempt_audit(job: JobState) -> None:
    with job.lock:
        job.ats_before = 0.0
        job.ats_after = 0.0
        job.matched_keywords = []
        job.missing_keywords = []
        job.coverage_report = {}
        job.research = {}
        job.warnings = []


def update_draft_coverage(job: JobState, markdown: str, jd_keywords):
    report = score_cv_against_jd(markdown, jd_keywords)
    with job.lock:
        job.ats_after = report.match_score_pct
        job.matched_keywords = report.cv_matched
        job.missing_keywords = report.missing
        job.coverage_report = report.to_dict()
    return report


def job_audit_context(job: JobState) -> dict[str, Any]:
    return {"coverage_report": job.coverage_report, "roadmap_status": job.roadmap_status,
            "review_history": job.review_history, "research": job.research}


def _load_original_source_records(job_dir: Path) -> list[SourceRecord]:
    """
    Load authoritative persisted source records or reconstruct them from legacy evidence.

    Precedence:
      1. Primary file: job_dir / "source_records.json"
      2. Secondary/output file: job_dir / "output" / "source_records.json"
      3. Legacy compatibility: job_dir / "source_evidence.txt" (ONLY when 1 & 2 are genuinely absent)

    If an authoritative records file (primary or output) exists but cannot be read,
    parsed as JSON, or validated for record integrity, an explicit ProvenanceIntegrityError
    is propagated.
    A corrupt primary file must NOT fall back to a valid output copy or legacy evidence.
    """
    job_dir = Path(job_dir)
    primary_file = job_dir / "source_records.json"
    output_file = job_dir / "output" / "source_records.json"

    authoritative_file: Path | None = None
    if primary_file.exists():
        authoritative_file = primary_file
    elif output_file.exists():
        authoritative_file = output_file

    if authoritative_file is not None:
        try:
            content = authoritative_file.read_text(encoding="utf-8")
        except OSError as exc:
            raise ProvenanceIntegrityError(
                f"Failed to read authoritative source records from {authoritative_file.name}: {exc}"
            ) from exc

        try:
            data = json.loads(content)
        except json.JSONDecodeError as exc:
            raise ProvenanceIntegrityError(
                f"Malformed JSON in authoritative source records {authoritative_file.name}: {exc.msg} (line {exc.lineno})"
            ) from exc

        if not isinstance(data, list):
            raise ProvenanceIntegrityError(
                f"Authoritative source records in {authoritative_file.name} must be a JSON array, got {type(data).__name__}"
            )

        try:
            return deserialize_records(data, validate=True)
        except Exception as exc:
            raise ProvenanceIntegrityError(
                f"Integrity check failed for {authoritative_file.name}: {exc}"
            ) from exc

    # Provenance records are genuinely absent: allow documented legacy compatibility path
    cached_evidence = job_dir / "source_evidence.txt"
    if cached_evidence.exists():
        try:
            lines = [
                line.strip()
                for line in cached_evidence.read_text(encoding="utf-8", errors="replace").splitlines()
                if line.strip()
            ]
        except OSError as exc:
            raise ProvenanceIntegrityError(
                f"Failed to read legacy source evidence from {cached_evidence.name}: {exc}"
            ) from exc

        records: list[SourceRecord] = []
        for line in lines:
            rec = SourceRecord(
                record_id=generate_record_id("source_evidence.txt", SourceRole.CANDIDATE_MATERIAL.value, None, line),
                source_role=SourceRole.CANDIDATE_MATERIAL.value,
                source_file="source_evidence.txt",
                content_hash=compute_content_hash(line),
                text=line,
                extraction_method=ExtractionMethod.LEGACY_MIGRATION.value,
                coordinates=None,
                extraction_warnings=("Reconstructed from legacy source_evidence.txt without coordinates",),
            )
            records.append(rec)
        return records

    return []


def _load_job_source_records(job_dir: Path) -> list[SourceRecord]:
    return reviewed_source_records(_load_original_source_records(job_dir), read_review_history(job_dir))


def job_audit_files(job: JobState) -> dict[str, str]:
    return {
        "source_records.json": json.dumps(job.source_records, ensure_ascii=False, indent=2),
        "original_sources.json": json.dumps([record.to_dict() for record in _load_original_source_records(job.job_dir)], ensure_ascii=False, indent=2),
        "evidence_reviews.json": json.dumps(job.review_history, ensure_ascii=False, indent=2),
    }


def publish_verified_job(job: JobState, files: dict, pdf_outcome: dict | None = None):
    files = {**files, **job_audit_files(job)}
    published = publish_revision(
        output_dir=job.job_dir / "output", job_id=job.job_id,
        artifact_revision=job.artifact_revision + 1, state_revision=job.state_revision,
        source_revision=job.source_revision, draft_revision=job.draft_revision,
        verification_passed=True, structural_valid=True, blocking_issues=[], exclusion_issues=[],
        files_to_publish=files, pdf_outcome=pdf_outcome, claims=job.claims,
        ats_before=job.ats_before, ats_after=job.ats_after,
        matched_keywords=job.matched_keywords, missing_keywords=job.missing_keywords, warnings=job.warnings,
        audit_context=job_audit_context(job),
    )
    job.artifact_revision = published.artifact_revision
    return published


def generate_job_roadmap(job: JobState, jd_text: str, report, cfg: config.EngineConfig) -> None:
    if not job.verification_passed:
        raise ValueError("Roadmap generation requires a verified CV.")
    job.roadmap_status = "generating"
    job.set_status("generating_roadmap")
    try:
        gap = generate_gap_analysis(job.cv_markdown, jd_text, report, cfg=cfg)
        if not gap.strip():
            raise ValueError("Roadmap provider returned empty content.")
        output_dir = job.job_dir / "output"
        manifest = load_manifest(output_dir)
        if manifest is None or manifest.draft_revision != job.draft_revision or manifest.source_revision != job.source_revision:
            raise ProvenanceIntegrityError("Roadmap revision is no longer current.")
        files = {}
        for filename in manifest.artifacts:
            path, _, permitted = get_artifact_file(output_dir, filename)
            if path is None or not permitted:
                raise ProvenanceIntegrityError("Verified artifact failed integrity checking.")
            files[filename] = path
        files["gap_analysis.md"] = gap
        job.roadmap_status = "available"
        job.roadmap_error = ""
        job.gap_analysis = gap
        publish_verified_job(job, files, manifest.pdf_outcome)
        job.set_status("completed")
    except Exception as exc:
        job.gap_analysis = ""
        job.roadmap_status = "failed"
        job.roadmap_error = format_safe_error(exc, provider=cfg.llm_provider, secrets=job._secrets)
        job.warnings.append("Roadmap unavailable; the verified CV remains downloadable. Retry roadmap generation when ready.")
        job.set_status("partial_success")
        job.log("Roadmap generation failed; verified CV retained. " + job.roadmap_error)


def _load_job_source_text(job_dir: Path) -> str:
    """
    Rebuild verification evidence from persisted client files, never from a draft.
    Uses authoritative source records when present; propagates ProvenanceIntegrityError
    on corruption rather than falling back to unvalidated legacy text.
    """
    job_dir = Path(job_dir)
    primary_file = job_dir / "source_records.json"
    output_file = job_dir / "output" / "source_records.json"

    # If modern authoritative records exist, load them (propagates ProvenanceIntegrityError on failure)
    if primary_file.exists() or output_file.exists():
        records = _load_job_source_records(job_dir)
        candidate_texts = [r.text for r in records if is_candidate_evidence(r)]
        return "\n\n".join(candidate_texts)

    # Genuine legacy compatibility: records genuinely absent
    cached_evidence = job_dir / "source_evidence.txt"
    if cached_evidence.exists():
        return cached_evidence.read_text(encoding="utf-8", errors="replace")

    # Historical pre-evidence fallback for ancient folders
    cv_files = list(job_dir.glob("old_cv.*")) + list(job_dir.glob("cv.*"))
    parts = [parse_old_cv(cv_files[0])] if cv_files else []
    for filename in ("new_experiences.txt", "questionnaire_answers.txt"):
        path = job_dir / filename
        if path.exists():
            parts.append(
                parse_new_experiences(path)
                if filename == "new_experiences.txt"
                else parse_questionnaire_answers(path)
            )
    parts.extend(parse_certificates(job_dir / "certificates"))
    return "\n\n".join(part for part in parts if part)


def format_verified_cv(markdown: str, output_dir: Path, generate_pdf: bool) -> dict:
    """Replace deliverables for an already verified draft; never retain an old PDF."""
    _remove_cv_deliverables(output_dir)
    (output_dir / "cv_tailored.md").write_text(markdown, encoding="utf-8")
    docx_path = output_dir / "cv_tailored.docx"
    md_to_docx(markdown, docx_path)
    result = {"docx_created": True, "pdf_created": False, "pdf_status": "disabled", "actual_pages": None}
    if generate_pdf:
        try:
            pdf_path = docx_to_pdf(docx_path)
            if not pdf_path.is_file() or pdf_path.stat().st_size == 0:
                raise PDFConversionError("PDF converter did not produce a file")
            result["pdf_created"] = True
            result["pdf_status"] = "available"
            cfg = config.get_config()
            result["actual_pages"] = validate_pdf_limits(pdf_path, cfg.limits)
            if result["actual_pages"] > cfg.target_pages:
                result["layout_warnings"] = [f"Rendered PDF has {result['actual_pages']} pages, above the {cfg.target_pages}-page target. No facts were dropped."]
        except PDFDependencyMissingError:
            result["pdf_created"] = False
            result["pdf_status"] = "unavailable"
            (output_dir / "cv_tailored.pdf").unlink(missing_ok=True)
            result["pdf_error"] = "PDF conversion is unavailable. The DOCX is available."
        except (PDFConversionError, TimeoutError, IngestionError):
            result["pdf_created"] = False
            result["pdf_status"] = "failed"
            (output_dir / "cv_tailored.pdf").unlink(missing_ok=True)
            result["pdf_error"] = "PDF conversion is unavailable or failed. The DOCX is available."
    return result


def run_pipeline(job: JobState, options: dict, submitted_key: str = "") -> JobState:
    folder = job.job_dir
    output_dir = folder / "output"
    token = None
    budget_token = None
    diagnostics_context = job_diagnostics(job)
    diagnostics_context.__enter__()
    job_cfg = None
    try:
        job.set_status("running")
        reset_attempt_audit(job)
        output_dir.mkdir(exist_ok=True)
        _remove_cv_deliverables(output_dir)
        job.completed_steps.clear()
        job.claims.clear()
        job.verification_passed = False
        job.coverage_ok = False
        job.cv_markdown = ""
        job.gap_analysis = ""
        job.roadmap_status = "unavailable"
        job.roadmap_error = ""
        job.error_message = ""
        job_cfg = _job_config(options, submitted_key)
        job._secrets = tuple(key for key in (
            submitted_key, job_cfg.openai_api_key, job_cfg.custom_api_key,
            job_cfg.gemini_api_key, job_cfg.anthropic_api_key
        ) if key)
        token = config.set_config(job_cfg)

        # Initialize request-scoped job execution budget (Findings 2, 5 & 10)
        budget = JobBudget(
            job_id=job.job_id,
            overall_timeout=getattr(job_cfg, "overall_timeout", 180.0),
            max_retries=getattr(job_cfg, "max_retries", 3),
            max_ocr_calls=getattr(job_cfg, "max_ocr_calls", 10),
        )
        budget_token = set_job_budget(budget)
        skip_research = options.get("skip_research", False)
        generate_pdf = options.get("generate_pdf", True)

        # -- Phase 1: Parse Inputs -----------------------------------------
        job.begin_step("step-1")
        job.log("--- Phase 1: Parsing inputs & OCR ---")

        # Locate CV file
        explicit_cv = options.get("cv_file")
        cv_file = resolve_cv_file(folder, explicit_cv)
        job.log(f"  [OK] CV file detected: {cv_file.name}")
        old_cv_text, cv_records, cv_warnings = parse_old_cv_with_provenance(cv_file)
        job.warnings.extend(cv_warnings)

        # Job Description
        jd_text = ""
        jd_records: list[SourceRecord] = []
        jd_file = folder / "job_description.txt"
        if not jd_file.exists():
            jd_candidates = list(folder.glob("job_description.*")) + list(folder.glob("jd.*"))
            if jd_candidates:
                jd_file = jd_candidates[0]

        if jd_file.exists():
            jd_text, jd_records, jd_warnings = parse_job_description_with_provenance(jd_file)
            job.warnings.extend(jd_warnings)
            job.log(f"  [OK] Job description: {len(jd_text.split()):,} words")
        else:
            job.log("  [WARN] No job description provided -- will request via questionnaire.")

        # Certificates
        certs_folder = folder / "certificates"
        certs, cert_records, cert_warnings = parse_certificates_with_provenance(certs_folder)
        job.warnings.extend(cert_warnings)
        if certs:
            job.log(f"  [OK] Processed {len(certs)} certificate(s)")

        # New experiences
        new_exp_file = folder / "new_experiences.txt"
        new_exp_text, new_exp_records, new_exp_warnings = (
            parse_new_experiences_with_provenance(new_exp_file) if new_exp_file.exists() else ("", [], [])
        )
        job.warnings.extend(new_exp_warnings)

        # Loose image OCR
        image_text, image_records, image_warnings = parse_images_with_provenance(folder, excluded_paths={cv_file, jd_file})
        job.warnings.extend(image_warnings)
        if image_text:
            job.log(f"  [OK] OCR extracted text from images ({len(image_text.split())} words)")
            new_exp_text = (new_exp_text + "\n\n" + image_text).strip() if new_exp_text else image_text

        # Previous answers
        answers_file = folder / "questionnaire_answers.txt"
        answers_text = parse_questionnaire_answers(answers_file)
        jd_text = apply_questionnaire_job_description(jd_text, answers_file)
        (folder / "target_job_description.txt").write_text(jd_text, encoding="utf-8")

        # Build questionnaire answers records
        answer_records: list[SourceRecord] = []
        if answers_file.exists():
            structured_ans = parse_questionnaire_fields(answers_file)
            for f_name, f_val in structured_ans.items():
                if not f_val or not f_val.strip():
                    continue
                if is_jd_field(f_name):
                    role = SourceRole.JD.value
                elif is_preference_field(f_name):
                    role = SourceRole.PREFERENCE.value
                else:
                    role = SourceRole.QUESTIONNAIRE_FACT.value
                coords = SourceCoordinates(section_heading=f_name)
                rec = SourceRecord(
                    record_id=generate_record_id("questionnaire_answers.txt", role, coords, f_val),
                    source_role=role,
                    source_file="questionnaire_answers.txt",
                    content_hash=compute_content_hash(f_val),
                    text=f_val,
                    extraction_method=ExtractionMethod.STRUCTURED_ANSWER.value,
                    coordinates=coords,
                )
                answer_records.append(rec)

        all_source_records: list[SourceRecord] = [
            *cv_records,
            *jd_records,
            *cert_records,
            *new_exp_records,
            *image_records,
            *answer_records,
        ]
        job.source_records = serialize_records(all_source_records)
        (folder / "source_records.json").write_text(
            json.dumps(job.source_records, indent=2), encoding="utf-8"
        )
        (output_dir / "source_records.json").write_text(
            json.dumps(job.source_records, indent=2), encoding="utf-8"
        )

        job.review_history = read_review_history(folder)
        all_source_records = reviewed_source_records(all_source_records, job.review_history)
        job.source_records = serialize_records(all_source_records)
        (output_dir / "source_records.json").write_text(json.dumps(job.source_records, ensure_ascii=False, indent=2), encoding="utf-8")
        source_text = "\n\n".join(record.text for record in all_source_records if is_candidate_evidence(record))
        job.source_revision = compute_source_revision(all_source_records)
        (folder / "source_evidence.txt").write_text(source_text, encoding="utf-8")

        job.completed_steps.append("step-1")

        # -- Phase 1.5: Intake Triage --------------------------------------
        job.begin_step("step-1_5")
        job.log("\n--- Phase 1.5: Intake triage quality gate ---")

        # Pass original candidate text and structured answers separately so
        # questionnaire labels (e.g. "Skills / technical proficiency: N/A")
        # never leak into candidate evidence or trigger section detectors.
        structured_answers = parse_questionnaire_fields(answers_file) if answers_file.exists() else None
        intake = assess_inputs(source_text, jd_text, answers=structured_answers or answers_text)
        job.profile_type = intake.profile_type
        job.options["profile_type"] = intake.profile_type
        job.log(f"  {intake.summary()}")

        if not intake.ready:
            q_path = output_dir / "QUESTIONNAIRE.md"
            generate_questionnaire(intake, q_path)
            job.questionnaire = [
                questionnaire_entry(c, job_cfg.output_language)
                for c in intake.missing
            ]
            job.set_status("needs_info")
            job.log(f"\n  [WARN] PIPELINE HALTED: Intake completeness is {intake.completeness_pct}%. Missing {len(intake.missing)} fields.")
            return job

        job.completed_steps.append("step-1_5")

        # -- Phase 2: JD Keyword Extraction ---------------------------------
        job.begin_step("step-2")
        job.log("\n--- Phase 2: JD keyword extraction & baseline coverage ---")

        jd_keywords = extract_jd_keywords(jd_text)
        pre_report = score_cv_against_jd(source_text, jd_keywords)
        job.ats_before = pre_report.match_score_pct
        job.log(f"  Found {len(jd_keywords)} relevant skills/keywords in JD")
        job.log(f"  Pre-rewrite JD keyword coverage: {job.ats_before}%")

        job.completed_steps.append("step-2")

        # -- Phase 3: Web Research -----------------------------------------
        job.begin_step("step-3")
        company_context_str = ""
        if not skip_research:
            job.log("\n--- Phase 3: Web research for company & role context ---")
            try:
                company_ctx = search_company(jd_text, cfg=job_cfg)
                company_context_str = company_ctx.summary()
                job.research = asdict(company_ctx)
                job.log(f"  Company research: {company_ctx.status}")
            except Exception as exc:
                job.log(f"  [WARN] Research failed (continuing gracefully): {format_safe_error(exc, provider='researcher')}")
        else:
            job.log("\n--- Phase 3: Web research (SKIPPED by user) ---")

        job.completed_steps.append("step-3")

        # -- Phase 4: LLM Rewrite -----------------------------------------
        job.begin_step("step-4")
        job.log(f"\n--- Phase 4: Grounded LLM rewrite via {job_cfg.llm_provider} ---")

        config.validate_config(job_cfg)

        combined_cv = source_text

        # Extract exclusions and target role preference (G03, G15)
        exclusions: list[str] = []
        target_role = ""
        if answers_file.exists():
            structured_ans = parse_questionnaire_fields(answers_file)
            for f_name, f_val in structured_ans.items():
                if f_val and f_val.strip():
                    if is_preference_field(f_name) and any(w in f_name.lower() for w in ("not want", "avoid", "exclusion")):
                        exclusions.append(f_val.strip())
                    elif is_preference_field(f_name) and "target" in f_name.lower():
                        target_role = f_val.strip()

        # Call rewrite with candidate_records (Finding 5)
        rewritten_md = rewrite_cv(
            old_cv_text=combined_cv,
            jd_text=jd_text,
            ats_report=pre_report,
            new_experiences="",
            certificates=[],
            company_context=company_context_str,
            profile_type=intake.profile_type,
            candidate_records=all_source_records,
            exclusions=exclusions,
            cfg=job_cfg,
        )
        job.draft_revision = compute_draft_revision(rewritten_md)
        post_report = update_draft_coverage(job, rewritten_md, jd_keywords)

        telem = get_last_telemetry()
        if telem:
            job.telemetry.append(asdict(telem))

        # Enforce fatal structural quality gate (G15 / Findings 3, 4, 5)
        fatal_issues = get_fatal_structural_issues() or _check_fatal_structural_issues(
            rewritten_md, profile_type=intake.profile_type, candidate_records=all_source_records
        )
        if fatal_issues:
            job.roadmap_status = "blocked"
            job.warnings.extend([f"Fatal structural issue: {iss}" for iss in fatal_issues])
            job.log(f"  [WARN] Incomplete or refused CV output detected ({len(fatal_issues)} issues): {', '.join(fatal_issues)}")
            _remove_cv_deliverables(output_dir)
            md_path = output_dir / "draft_cv.md"
            md_path.write_text(rewritten_md, encoding="utf-8")
            job.cv_markdown = rewritten_md
            job.artifact_revision += 1
            published = publish_revision(
                output_dir=output_dir,
                job_id=job.job_id,
                artifact_revision=job.artifact_revision,
                state_revision=job.state_revision,
                source_revision=job.source_revision,
                draft_revision=compute_draft_revision(rewritten_md),
                verification_passed=False,
                structural_valid=False,
                blocking_issues=fatal_issues,
                exclusion_issues=[],
                files_to_publish={"draft_cv.md": rewritten_md, **job_audit_files(job)},
                claims=job.claims,
                ats_before=job.ats_before,
                ats_after=job.ats_after,
                matched_keywords=job.matched_keywords,
                missing_keywords=job.missing_keywords,
                warnings=job.warnings,
                audit_context=job_audit_context(job),
            )
            job.artifact_revision = published.artifact_revision
            job.set_status("blocked_structure")
            job.log("\n  [!!] PIPELINE BLOCKED: Incomplete or refused CV output. Deliverables held. Draft saved to output/draft_cv.md for review/correction.")
            return job

        advisory_issues = get_last_structural_issues()
        if advisory_issues:
            job.warnings.extend([f"Structural warning: {iss}" for iss in advisory_issues])
            job.log(f"  [WARN] Structural check noted ({len(advisory_issues)} issues): {', '.join(advisory_issues)}")

        md_path = output_dir / "draft_cv.md"
        md_path.write_text(rewritten_md, encoding="utf-8")
        job.cv_markdown = rewritten_md
        job.log(f"  [OK] Rewritten CV generated ({len(rewritten_md.split()):,} words)")

        job.completed_steps.append("step-4")

        # -- Phase 5: Fact-Check Verification Gate -------------------------
        job.begin_step("step-5")
        job.log("\n--- Phase 5: Anti-hallucination fact-check verification ---")

        candidate_records = [r for r in all_source_records if is_candidate_evidence(r)]
        draft_rev = compute_draft_revision(rewritten_md)
        source_rev = compute_source_revision(candidate_records)
        job.draft_revision = draft_rev
        job.source_revision = source_rev

        verification = verify_cv(
            rewritten_md,
            candidate_records,
            strict=True,
            draft_revision=draft_rev,
            source_revision=source_rev,
            target_role=target_role,
            exclusions=exclusions,
        )
        enforce_review_holds(verification, job.review_history, candidate_records)

        job.claims = [_claim_to_dict(claim) for claim in verification.claims]
        job.verification_passed = verification.passed
        job.coverage_ok = verification.coverage_ok

        vr_md = generate_verification_report_md(verification)
        (output_dir / "verification_report.md").write_text(vr_md, encoding="utf-8")

        job.log(f"  Checked {len(verification.claims)} factual claims: {sum(1 for c in verification.claims if c.verified)} verified")

        if not verification.passed:
            job.roadmap_status = "blocked"
            job.artifact_revision += 1
            published = publish_revision(
                output_dir=output_dir,
                job_id=job.job_id,
                artifact_revision=job.artifact_revision,
                state_revision=job.state_revision,
                source_revision=source_rev,
                draft_revision=draft_rev,
                verification_passed=False,
                structural_valid=True,
                blocking_issues=[],
                exclusion_issues=[],
                files_to_publish={
                    "draft_cv.md": rewritten_md,
                    "verification_report.md": vr_md,
                    **job_audit_files(job),
                },
                claims=job.claims,
                ats_before=job.ats_before,
                ats_after=job.ats_after,
                matched_keywords=job.matched_keywords,
                missing_keywords=job.missing_keywords,
                warnings=job.warnings,
                audit_context=job_audit_context(job),
            )
            job.artifact_revision = published.artifact_revision
            _remove_cv_deliverables(output_dir)
            job.set_status("blocked_hallucination")
            job.log("\n  [!!] CV requires factual review. Deliverables held.")
            return job

        job.completed_steps.append("step-5")

        # -- Phase 6: Formatting & Deliverables ----------------------------
        job.begin_step("step-6")
        job.log("\n--- Phase 6: Formatting DOCX/PDF & calculating post-score ---")

        formatted = format_verified_cv(rewritten_md, output_dir, generate_pdf)
        job.warnings.extend(formatted.get("layout_warnings", []))
        job.log("  [OK] Formatted DOCX created")
        if formatted.get("pdf_error"):
            job.log(formatted["pdf_error"])

        # Use the original JD vocabulary so before/after coverage is comparable.
        job.log(f"  [OK] Post-rewrite JD keyword coverage: {job.ats_after}% (change: {(job.ats_after - job.ats_before):+.1f}%)")

        files_to_publish: dict[str, Any] = {
            "cv_tailored.md": rewritten_md,
            "draft_cv.md": rewritten_md,
            "verification_report.md": vr_md,
            "source_records.json": json.dumps(job.source_records, ensure_ascii=False, indent=2),
            "evidence_reviews.json": json.dumps(job.review_history, ensure_ascii=False, indent=2),
        }
        docx_file = output_dir / "cv_tailored.docx"
        if docx_file.is_file():
            files_to_publish["cv_tailored.docx"] = docx_file
        pdf_file = output_dir / "cv_tailored.pdf"
        if pdf_file.is_file():
            files_to_publish["cv_tailored.pdf"] = pdf_file

        publish_verified_job(job, files_to_publish, formatted)
        job.completed_steps.append("step-6")
        job.begin_step("step-7")
        job.log("Verified CV published. Generating the optional roadmap against final coverage...")
        generate_job_roadmap(job, jd_text, post_report, job_cfg)
        if job.roadmap_status == "available":
            job.completed_steps.append("step-7")
            job.log("CV and roadmap completed.")
        return job

    except Exception as exc:
        job.verification_passed = False
        safe_msg = format_safe_error(exc, provider=getattr(job_cfg, "llm_provider", "pipeline"))
        for secret in job._secrets:
            if secret:
                safe_msg = safe_msg.replace(secret, "[REDACTED]")
        job.error_message = f"Pipeline failed ({type(exc).__name__}): {safe_msg}"
        job.set_status("failed")
        job.log(job.error_message)
        return job

    finally:
        if budget_token is not None:
            reset_job_budget(budget_token)
        if token is not None:
            config.reset_config(token)
        job._secrets = ()
        diagnostics_context.__exit__(None, None, None)

