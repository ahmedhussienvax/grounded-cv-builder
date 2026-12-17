"""
cv_engine/parsers.py
────────────────────
Phase 1 — Input parsing with reliable extraction and stable provenance tracking (G02 & G06).
Converts raw user files (PDF, DOCX, MD, TXT, images) into plain text and typed SourceRecords.
Preserves page order, native text, and hyperlinked/nested content.
Provides strict candidate CV discovery and clear separation of concerns.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from . import config
from .limits import (
    PayloadTooLargeError,
    ParserTimeoutError,
    validate_extracted_text_limit,
    validate_image_decode,
    validate_pdf_limits,
)
from .parser_process import NativeParserSession
from .provenance import (
    deserialize_records,
    ExtractionMethod,
    SourceCoordinates,
    SourceRecord,
    SourceRole,
    compute_content_hash,
    generate_record_id,
)


class MultipleCandidateCVError(Exception):
    """Raised when multiple candidate CV files are detected without explicit selection."""
    pass


_NON_CV_FILENAMES = {
    "source_evidence.txt",
    "target_job_description.txt",
    "questionnaire_answers.txt",
    "questionnaire.md",
    "verification_report.md",
    "job_state.json",
    "source_records.json",
    "draft_cv.md",
    "gap_analysis.md",
    "cv_tailored.docx",
    "cv_tailored.pdf",
    "cv_tailored.md",
    "ats_score.json",
    "audit_report.json",
}

_CV_EXTENSIONS = {
    ".pdf", ".docx", ".md", ".txt", ".text",
    ".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp",
}


def find_cv_candidates(folder: Path | str) -> list[Path]:
    """Find all candidate CV files in the folder, ignoring generated files, outputs, and non-CV inputs."""
    folder = Path(folder)
    if not folder.exists() or not folder.is_dir():
        return []

    candidates: list[Path] = []
    for f in sorted(folder.iterdir()):
        if not f.is_file():
            continue
        name_lower = f.name.lower()
        if name_lower in _NON_CV_FILENAMES:
            continue
        # Disregard job descriptions, new exp notes, preferences
        if "job_description" in name_lower or name_lower.startswith("jd.") or name_lower == "jd":
            continue
        if "new_exp" in name_lower or "preference" in name_lower or "questionnaire" in name_lower:
            continue
        if f.suffix.lower() in _CV_EXTENSIONS:
            candidates.append(f)
    return candidates


def resolve_cv_file(folder: Path | str, explicit_cv: Path | str | None = None) -> Path:
    """
    Resolve the single candidate CV file.
    If multiple candidate files exist and no explicit CV is specified, raises MultipleCandidateCVError.
    """
    folder = Path(folder).resolve()
    if explicit_cv is not None and str(explicit_cv).strip():
        exp_path = Path(explicit_cv)
        if not exp_path.is_absolute():
            exp_path = folder / exp_path
        if not exp_path.is_file():
            raise FileNotFoundError(f"Explicit CV file not found: {exp_path}")
        return exp_path

    candidates = find_cv_candidates(folder)
    if not candidates:
        raise FileNotFoundError(f"No candidate CV file found in {folder}")
    if len(candidates) > 1:
        names = [c.name for c in candidates]
        raise MultipleCandidateCVError(
            f"Multiple candidate CV files found in {folder.name}: {names}. Specify --cv explicitly to choose one."
        )
    return candidates[0]


# ── PDF ───────────────────────────────────────────────────────────────────────
def _parse_pdf_blocks(
    path: Path,
    source_role: str = SourceRole.CANDIDATE_MATERIAL.value,
) -> tuple[str, list[SourceRecord], list[str]]:
    """
    Extract text from PDF page by page.
    Preserves page order and native text.
    Only runs OCR on pages that have sparse/missing text (< 15 words).
    Ensures temporary images are unlinked in a finally block on both success and failure.
    """
    records: list[SourceRecord] = []
    warnings: list[str] = []
    file_name = path.name
    session = NativeParserSession(path, config.get_config().limits)
    pages = session.call("pdf_extract")["pages"]
    for page_idx, native_text in enumerate(pages, 1):
        words = native_text.strip().split()
        # If native text is sufficient (at least 15 words), use native text directly
        if len(words) >= 15:
            coords = SourceCoordinates(page_number=page_idx, line_start=1)
            clean_text = native_text.strip()
            rec = SourceRecord(
                record_id=generate_record_id(file_name, source_role, coords, clean_text),
                source_role=source_role,
                source_file=file_name,
                content_hash=compute_content_hash(clean_text),
                text=clean_text,
                extraction_method=ExtractionMethod.NATIVE_TEXT.value,
                coordinates=coords,
                is_machine_extracted=False,
            )
            records.append(rec)
        else:
            # Sparse or missing text layer -> attempt OCR on this page
            from .ocr import ocr_image

            tmp_path: Path | None = None
            clean_native = native_text.strip()
            try:
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                    tmp_path = Path(tmp.name)
                session.call("pdf_render", page_number=page_idx, render_path=str(tmp_path))
                page_text = ocr_image(tmp_path, use_llm=True)
                clean_ocr = (page_text or "").strip()

                coords = SourceCoordinates(page_number=page_idx, line_start=1)

                if clean_ocr and clean_native:
                    if clean_native.lower() not in clean_ocr.lower():
                        # Conflicting or divergent extraction: preserve both as evidence
                        warnings.append(
                            f"Page {page_idx}: Sparse native text ('{clean_native[:40]}...') differed from OCR extraction. Preserving both as evidence."
                        )
                        rec_native = SourceRecord(
                            record_id=generate_record_id(file_name, source_role, coords, clean_native),
                            source_role=source_role,
                            source_file=file_name,
                            content_hash=compute_content_hash(clean_native),
                            text=clean_native,
                            extraction_method=ExtractionMethod.NATIVE_TEXT.value,
                            coordinates=coords,
                            is_machine_extracted=False,
                        )
                        records.append(rec_native)

                    rec_ocr = SourceRecord(
                        record_id=generate_record_id(file_name, source_role, coords, clean_ocr),
                        source_role=source_role,
                        source_file=file_name,
                        content_hash=compute_content_hash(clean_ocr),
                        text=clean_ocr,
                        extraction_method=ExtractionMethod.OCR.value,
                        coordinates=coords,
                        is_machine_extracted=True,
                    )
                    records.append(rec_ocr)

                elif clean_ocr:
                    rec_ocr = SourceRecord(
                        record_id=generate_record_id(file_name, source_role, coords, clean_ocr),
                        source_role=source_role,
                        source_file=file_name,
                        content_hash=compute_content_hash(clean_ocr),
                        text=clean_ocr,
                        extraction_method=ExtractionMethod.OCR.value,
                        coordinates=coords,
                        is_machine_extracted=True,
                    )
                    records.append(rec_ocr)

                elif clean_native:
                    warnings.append(f"Page {page_idx}: OCR returned no text; retained sparse native text.")
                    rec_native = SourceRecord(
                        record_id=generate_record_id(file_name, source_role, coords, clean_native),
                        source_role=source_role,
                        source_file=file_name,
                        content_hash=compute_content_hash(clean_native),
                        text=clean_native,
                        extraction_method=ExtractionMethod.NATIVE_TEXT.value,
                        coordinates=coords,
                        is_machine_extracted=False,
                    )
                    records.append(rec_native)

                else:
                    warnings.append(f"Page {page_idx}: Produced no readable text from native text layer or OCR.")

            except (ParserTimeoutError, TimeoutError):
                raise
            except Exception as exc:
                warnings.append(f"Page {page_idx}: OCR extraction failed: {exc}")
                if clean_native:
                    coords = SourceCoordinates(page_number=page_idx, line_start=1)
                    rec = SourceRecord(
                        record_id=generate_record_id(file_name, source_role, coords, clean_native),
                        source_role=source_role,
                        source_file=file_name,
                        content_hash=compute_content_hash(clean_native),
                        text=clean_native,
                        extraction_method=ExtractionMethod.NATIVE_TEXT.value,
                        coordinates=coords,
                        is_machine_extracted=False,
                        extraction_warnings=(f"OCR failed; retained sparse native text: {exc}",),
                    )
                    records.append(rec)
            finally:
                if tmp_path is not None:
                    try:
                        tmp_path.unlink(missing_ok=True)
                    except Exception:
                        pass

    full_text = "\n\n".join(r.text for r in records if r.text.strip())
    return full_text, records, warnings


def _parse_pdf(path: Path) -> str:
    text, _, _ = _parse_pdf_blocks(path)
    return text


# ── DOCX ──────────────────────────────────────────────────────────────────────
def _parse_docx_blocks(
    path: Path,
    source_role: str = SourceRole.CANDIDATE_MATERIAL.value,
) -> tuple[str, list[SourceRecord], list[str]]:
    session = NativeParserSession(path, config.get_config().limits)
    result = session.call("docx_extract", source_role=source_role)
    return result["text"], deserialize_records(result["records"]), result["warnings"]


def _parse_docx(path: Path) -> str:
    text, _, _ = _parse_docx_blocks(path)
    return text


# ── Markdown / plain text ─────────────────────────────────────────────────────
def _parse_text_blocks(
    path: Path,
    source_role: str = SourceRole.CANDIDATE_MATERIAL.value,
    is_required: bool | None = None,
) -> tuple[str, list[SourceRecord], list[str]]:
    cfg = config.get_config()
    if path.stat().st_size > cfg.limits.max_file_bytes:
        raise PayloadTooLargeError(
            f"File '{path.name}' ({path.stat().st_size} bytes) exceeds maximum allowed size of {cfg.limits.max_file_bytes} bytes."
        )

    raw = path.read_text(encoding="utf-8", errors="replace")
    if is_required is None:
        is_req = source_role in (SourceRole.CANDIDATE_MATERIAL.value, SourceRole.JD.value)
    else:
        is_req = is_required
    raw = validate_extracted_text_limit(raw, cfg.limits, filename=path.name, is_required=is_req)

    records: list[SourceRecord] = []
    warnings: list[str] = []
    file_name = path.name

    lines = raw.splitlines()
    block_idx = 0
    current_heading = ""
    for line_idx, line in enumerate(lines, 1):
        s_line = line.strip()
        if not s_line:
            continue
        if s_line.startswith("#"):
            current_heading = s_line.lstrip("#").strip()
        coords = SourceCoordinates(
            line_start=line_idx,
            line_end=line_idx,
            block_index=block_idx,
            section_heading=current_heading,
        )
        rec = SourceRecord(
            record_id=generate_record_id(file_name, source_role, coords, s_line),
            source_role=source_role,
            source_file=file_name,
            content_hash=compute_content_hash(s_line),
            text=s_line,
            extraction_method=ExtractionMethod.NATIVE_TEXT.value,
            coordinates=coords,
        )
        records.append(rec)
        block_idx += 1

    return raw, records, warnings


def _parse_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


# ── Image support ─────────────────────────────────────────────────────────────
def _parse_image_blocks(
    path: Path,
    source_role: str = SourceRole.CANDIDATE_MATERIAL.value,
) -> tuple[str, list[SourceRecord], list[str]]:
    from .ocr import ocr_image

    records: list[SourceRecord] = []
    warnings: list[str] = []
    file_name = path.name
    cfg = config.get_config()
    if path.exists() and path.is_file():
        validate_image_decode(path, cfg.limits, filename=file_name)

    try:
        text = ocr_image(path, use_llm=True)
        clean = (text or "").strip()
        if clean:
            coords = SourceCoordinates(block_index=0, line_start=1)
            rec = SourceRecord(
                record_id=generate_record_id(file_name, source_role, coords, clean),
                source_role=source_role,
                source_file=file_name,
                content_hash=compute_content_hash(clean),
                text=clean,
                extraction_method=ExtractionMethod.OCR.value,
                coordinates=coords,
                is_machine_extracted=True,
            )
            records.append(rec)
            return clean, records, warnings
        return "", records, warnings
    except Exception as exc:
        warnings.append(f"{file_name}: OCR extraction failed: {exc}")
        return "", records, warnings


def _parse_image(path: Path) -> str:
    from .ocr import ocr_image
    return ocr_image(path, use_llm=True)


# ── Public API ────────────────────────────────────────────────────────────────
def parse_old_cv_with_provenance(
    path: Path | str,
    source_role: str = SourceRole.CANDIDATE_MATERIAL.value,
) -> tuple[str, list[SourceRecord], list[str]]:
    """
    Parse candidate CV and return (text, records, warnings).
    Fails fast with ValueError if extracted text is empty.
    Enforces file size and extracted character bounds (Finding 7).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CV file not found: {path}")

    cfg = config.get_config()
    if path.stat().st_size > cfg.limits.max_file_bytes:
        raise PayloadTooLargeError(
            f"Candidate CV file '{path.name}' ({path.stat().st_size} bytes) exceeds maximum allowed size of {cfg.limits.max_file_bytes} bytes."
        )

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        text, records, warnings = _parse_pdf_blocks(path, source_role=source_role)
    elif suffix == ".docx":
        text, records, warnings = _parse_docx_blocks(path, source_role=source_role)
    elif suffix in {".md", ".txt", ".text"}:
        text, records, warnings = _parse_text_blocks(path, source_role=source_role)
    elif suffix in {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}:
        text, records, warnings = _parse_image_blocks(path, source_role=source_role)
    else:
        raise ValueError(f"Unsupported CV format: {suffix}. Use .pdf, .docx, .md, .txt, or image files")

    if not text.strip():
        raise ValueError(f"Extracted CV text is empty from '{path.name}'. Check file contents or permissions.")

    # Enforce character bounds for required input (Finding 7: raise PayloadTooLargeError if exceeded)
    text = validate_extracted_text_limit(text, cfg.limits, filename=path.name, is_required=True)

    return text, records, warnings


def parse_old_cv(path: Path | str) -> str:
    """Parse CV file into string, preserving backward compatibility."""
    text, _, _ = parse_old_cv_with_provenance(path)
    return text


def parse_job_description_with_provenance(
    path: Path | str,
) -> tuple[str, list[SourceRecord], list[str]]:
    """Parse job description into JD-attributed source records (Finding 7)."""
    cfg = config.get_config()
    p = Path(path)
    if p.exists() and p.is_file():
        if p.stat().st_size > cfg.limits.max_file_bytes:
            raise PayloadTooLargeError(
                f"Job description file '{p.name}' ({p.stat().st_size} bytes) exceeds maximum allowed size of {cfg.limits.max_file_bytes} bytes."
            )
        suffix = p.suffix.lower()
        if suffix == ".pdf":
            t, r, w = _parse_pdf_blocks(p, source_role=SourceRole.JD.value)
        elif suffix == ".docx":
            t, r, w = _parse_docx_blocks(p, source_role=SourceRole.JD.value)
        elif suffix in {".md", ".txt", ".text"}:
            t, r, w = _parse_text_blocks(p, source_role=SourceRole.JD.value)
        elif suffix in {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}:
            t, r, w = _parse_image_blocks(p, source_role=SourceRole.JD.value)
        else:
            raise ValueError(f"Unsupported job description format: {suffix}")

        t = validate_extracted_text_limit(t, cfg.limits, filename=p.name, is_required=True)
        return t, r, w

    raw = str(path)
    raw = validate_extracted_text_limit(raw, cfg.limits, filename="job_description.txt", is_required=True)
    coords = SourceCoordinates(block_index=0, line_start=1)
    rec = SourceRecord(
        record_id=generate_record_id("job_description.txt", SourceRole.JD.value, coords, raw),
        source_role=SourceRole.JD.value,
        source_file="job_description.txt",
        content_hash=compute_content_hash(raw),
        text=raw,
        extraction_method=ExtractionMethod.USER_INPUT.value,
        coordinates=coords,
    )
    return raw, [rec], []


def parse_job_description(path: Path | str) -> str:
    """Read the job description. Backward compatible string pass-through."""
    p = Path(path)
    if p.exists() and p.is_file():
        return parse_old_cv(p)
    return str(path)


def parse_certificates_with_provenance(
    folder: Path | str,
) -> tuple[list[str], list[SourceRecord], list[str]]:
    """
    Extract certificate names and content.
    Failures on optional certificates record warnings rather than crashing the pipeline (Finding 7).
    """
    folder = Path(folder)
    if not folder.exists() or not folder.is_dir():
        return [], [], []

    cfg = config.get_config()
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
    valid_exts = {".pdf", ".docx", ".md", ".txt"} | image_exts
    snippets: list[str] = []
    records: list[SourceRecord] = []
    warnings: list[str] = []

    cert_files = [f for f in sorted(folder.iterdir()) if f.is_file() and f.suffix.lower() in valid_exts]
    if len(cert_files) > cfg.limits.max_files_per_job:
        warnings.append(
            f"Found {len(cert_files)} certificates, exceeding limit of {cfg.limits.max_files_per_job}. Remaining skipped."
        )
        cert_files = cert_files[:cfg.limits.max_files_per_job]

    for f in cert_files:
        suffix = f.suffix.lower()
        if f.stat().st_size > cfg.limits.max_file_bytes:
            warnings.append(
                f"Certificate '{f.name}' exceeds maximum file size ({f.stat().st_size} > {cfg.limits.max_file_bytes} bytes). Skipped."
            )
            continue

        try:
            if suffix == ".pdf":
                t, r, w = _parse_pdf_blocks(f, source_role=SourceRole.CANDIDATE_MATERIAL.value)
            elif suffix == ".docx":
                t, r, w = _parse_docx_blocks(f, source_role=SourceRole.CANDIDATE_MATERIAL.value)
            elif suffix in {".md", ".txt"}:
                t, r, w = _parse_text_blocks(f, source_role=SourceRole.CANDIDATE_MATERIAL.value, is_required=False)
            elif suffix in image_exts:
                t, r, w = _parse_image_blocks(f, source_role=SourceRole.CANDIDATE_MATERIAL.value)
            else:
                continue

            warnings.extend(w)
            if t.strip():
                bounded_t = validate_extracted_text_limit(t, cfg.limits, filename=f.name, is_required=False)
                if len(t) > cfg.limits.max_extracted_chars:
                    warnings.append(f"Certificate '{f.name}' text truncated at {cfg.limits.max_extracted_chars} characters limit.")
                snippets.append(bounded_t)
                records.extend(r)
            else:
                warnings.append(f"Certificate {f.name} produced empty text.")
        except Exception as exc:
            warnings.append(f"Certificate {f.name} failed to parse: {exc}")

    return snippets, records, warnings


def parse_certificates(folder: Path | str) -> list[str]:
    snippets, _, _ = parse_certificates_with_provenance(folder)
    return snippets


def parse_images_with_provenance(
    folder: Path | str,
    excluded_paths: set[Path] | None = None,
) -> tuple[str, list[SourceRecord], list[str]]:
    folder = Path(folder)
    if not folder.exists() or not folder.is_dir():
        return "", [], []

    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
    excluded = {path.resolve() for path in (excluded_paths or set())}
    texts: list[str] = []
    records: list[SourceRecord] = []
    warnings: list[str] = []

    for f in sorted(folder.iterdir()):
        if f.resolve() in excluded:
            continue
        if f.is_file() and f.suffix.lower() in image_exts:
            try:
                t, r, w = _parse_image_blocks(f, source_role=SourceRole.CANDIDATE_MATERIAL.value)
                warnings.extend(w)
                if t.strip():
                    texts.append(f"[From image: {f.name}]\n{t}")
                    records.extend(r)
            except Exception as exc:
                warnings.append(f"{f.name}: could not OCR: {exc}")

    return "\n\n".join(texts), records, warnings


def parse_images(folder: Path | str, excluded_paths: set[Path] | None = None) -> str:
    text, _, _ = parse_images_with_provenance(folder, excluded_paths)
    return text


def parse_new_experiences_with_provenance(
    path: Path | str,
) -> tuple[str, list[SourceRecord], list[str]]:
    p = Path(path)
    if not p.exists() or not p.is_file():
        return "", [], []
    return _parse_text_blocks(p, source_role=SourceRole.CANDIDATE_MATERIAL.value)


def parse_new_experiences(path: Path | str) -> str:
    text, _, _ = parse_new_experiences_with_provenance(path)
    return text


def summarise_input(
    old_cv: str,
    jd: str,
    certs: list[str],
    new_exp: str,
) -> str:
    lines = [
        f"  Old CV:            {len(old_cv.split()):,} words",
        f"  Job description:   {len(jd.split()):,} words",
        f"  Certificates:      {len(certs)} file(s)",
        f"  New experiences:   {'yes' if new_exp.strip() else 'none'}",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse
    import json
    import sys

    parser = argparse.ArgumentParser(description="Isolated CV Engine Parser Runner (Finding 3)")
    parser.add_argument("--validate-pdf", help="Path to PDF file to validate")
    parser.add_argument("--parse-pdf", help="Path to PDF file to parse")
    parser.add_argument("--output", help="Optional output JSON path")
    args = parser.parse_args()

    if args.validate_pdf:
        cfg = config.get_config()
        validate_pdf_limits(Path(args.validate_pdf), limits=cfg.limits)
        print("OK")
        sys.exit(0)

    if args.parse_pdf:
        cfg = config.get_config()
        text, records, warnings = parse_old_cv_with_provenance(args.parse_pdf, cfg)
        if args.output:
            data = {"text": text, "records": [r.to_dict() for r in records], "warnings": warnings}
            Path(args.output).write_text(json.dumps(data), encoding="utf-8")
        print("OK")
        sys.exit(0)
