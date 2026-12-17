"""Attributed factual changes and review holds, separate from immutable uploads."""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from . import config

from .provenance import (
    ProvenanceIntegrityError, SourceRecord, SourceRole, compute_source_revision,
    create_correction_record, is_candidate_evidence,
    compute_draft_revision,
    unique_source_records,
)


@dataclass(frozen=True)
class DraftVersion:
    artifact_revision: int
    source_revision: str
    draft_revision: str

    @classmethod
    def from_dict(cls, request: dict) -> DraftVersion:
        if not isinstance(request, dict):
            raise ValueError("Supply the editor's artifact, source and draft revisions.")
        version = cls(**request)
        if type(version.artifact_revision) is not int or version.artifact_revision < 0:
            raise ValueError("Artifact revision must be a nonnegative integer.")
        if any(not isinstance(revision, str) or len(revision) > 64 for revision in (version.source_revision, version.draft_revision)):
            raise ValueError("Source and draft revisions must be bounded text.")
        return version

    def matches(self, job) -> bool:
        return self == DraftVersion(job.artifact_revision, job.source_revision, job.draft_revision)


@dataclass(frozen=True)
class ReviewChange:
    action: str
    expected_revision: int
    expected_source_revision: str
    parent_record_id: str = ""
    text: str = ""
    author: str = "local operator"
    confirmation_method: str = ""
    claim_index: int | None = None

    @classmethod
    def from_dict(cls, request: dict) -> ReviewChange:
        change = cls(**request)
        if change.action not in {"draft", "ocr", "evidence", "unresolved"}:
            raise ValueError("Choose draft correction, OCR correction, confirmed evidence, or unresolved.")
        if type(change.expected_revision) is not int or change.expected_revision < 0:
            raise ValueError("Supply the current artifact revision.")
        for text in (change.expected_source_revision, change.parent_record_id, change.text, change.author, change.confirmation_method):
            if not isinstance(text, str) or len(text) > 100000:
                raise ValueError("Review fields must be bounded text.")
        if len(change.author) > 200 or len(change.parent_record_id) > 80 or len(change.expected_source_revision) > 64:
            raise ValueError("Review identity fields exceed their limits.")
        if change.action in {"ocr", "evidence"} and (not change.text.strip() or not change.parent_record_id):
            raise ValueError("Source changes need text and a candidate source record.")
        required_method = {"ocr": {"checked_original"}, "evidence": {"client_confirmed", "document_confirmed"}}
        if change.action in required_method and change.confirmation_method not in required_method[change.action]:
            raise ValueError("Confirm how the original or client evidence was checked.")
        if change.claim_index is not None and (type(change.claim_index) is not int or change.claim_index < 0):
            raise ValueError("Claim index must be a nonnegative integer.")
        return change


def read_review_history(job_dir: Path) -> list[dict]:
    path = job_dir / "evidence_reviews.json"
    if not path.exists():
        return []
    try:
        history = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ProvenanceIntegrityError("Factual review history cannot be read.") from exc
    if not isinstance(history, list) or len(history) > 512:
        raise ProvenanceIntegrityError("Invalid factual review history.")
    for index, event in enumerate(history):
        if not isinstance(event, dict) or event.get("sequence") != index + 1:
            raise ProvenanceIntegrityError("Invalid factual review sequence.")
        if event.get("action") not in {"draft", "ocr", "evidence", "unresolved"}:
            raise ProvenanceIntegrityError("Invalid factual review action.")
        if not isinstance(event.get("base_source_revision"), str):
            raise ProvenanceIntegrityError("Missing factual review source revision.")
    return history


def reviewed_source_records(originals: list[SourceRecord], history: list[dict]) -> list[SourceRecord]:
    originals = unique_source_records(originals)
    base_revision = compute_source_revision(originals)
    active = {record.record_id: record for record in originals}
    order = list(active)
    for event in history:
        if event["base_source_revision"] != base_revision or event["action"] not in {"ocr", "evidence"}:
            continue
        corrected = SourceRecord.from_dict(event.get("record"))
        parent = active.get(corrected.parent_record_id)
        if corrected.source_role != SourceRole.CORRECTION.value or parent is None or not is_candidate_evidence(parent):
            raise ProvenanceIntegrityError("Factual review parent is not active candidate evidence.")
        if event["action"] == "ocr":
            if event.get("confirmation_method") != "checked_original":
                raise ProvenanceIntegrityError("OCR correction lacks original-document confirmation.")
            order[order.index(parent.record_id)] = corrected.record_id
            del active[parent.record_id]
        elif event.get("confirmation_method") not in {"client_confirmed", "document_confirmed"}:
            raise ProvenanceIntegrityError("New evidence lacks client or document confirmation.")
        else:
            if corrected.record_id not in active:
                order.append(corrected.record_id)
        active[corrected.record_id] = corrected
    return [active[record_id] for record_id in order]


def record_review(job, originals: list[SourceRecord], change: ReviewChange, draft_text: str) -> list[SourceRecord]:
    history = read_review_history(job.job_dir)
    if len(history) >= 512:
        raise ValueError("Review history limit reached; export this audit and start a new job.")
    active = reviewed_source_records(originals, history)
    validate_review_target(job, active, change)
    parent = next((record for record in active if record.record_id == change.parent_record_id), None)
    claim = job.claims[change.claim_index] if change.claim_index is not None else None
    event = {
        "sequence": len(history) + 1, "action": change.action, "author": change.author.strip() or "local operator",
        "confirmation_method": change.confirmation_method, "timestamp": time.time(),
        "base_source_revision": compute_source_revision(originals), "source_revision_before": compute_source_revision(active),
        "artifact_revision": job.artifact_revision, "draft_revision_before": job.draft_revision,
        "draft_revision_after": compute_draft_revision(draft_text),
        "claim": claim, "record": create_correction_record(parent, change.text, change.author, change.confirmation_method).to_dict() if change.action in {"ocr", "evidence"} else None,
    }
    history.append(event)
    revised = reviewed_source_records(originals, history)
    if sum(len(record.text) for record in revised) > config.get_config().max_context_chars:
        raise ValueError("Confirmed evidence exceeds the configured context budget.")
    event["source_revision_after"] = compute_source_revision(revised)
    path = job.job_dir / "evidence_reviews.json"
    temporary = path.with_name(path.name + ".tmp." + uuid.uuid4().hex)
    try:
        temporary.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    job.review_history = history
    return revised


def validate_review_target(job, active: list[SourceRecord], change: ReviewChange) -> None:
    parent = next((record for record in active if record.record_id == change.parent_record_id), None)
    if change.action in {"ocr", "evidence"} and (parent is None or not is_candidate_evidence(parent)):
        raise ValueError("Select active candidate evidence; job requirements and research cannot confirm facts.")
    if change.action == "ocr":
        prior_ocr = any(event.get("record", {}).get("record_id") == parent.record_id and event["action"] == "ocr" for event in read_review_history(job.job_dir) if event.get("record"))
        if not parent.is_machine_extracted and not prior_ocr:
            raise ValueError("Select an OCR transcription for original-document correction.")
        if change.text.strip() == parent.text.strip():
            raise ValueError("The OCR transcription has not changed.")
    if change.action == "unresolved" and change.claim_index is None:
        raise ValueError("Select the claim that remains unresolved.")
    if change.claim_index is not None and change.claim_index >= len(job.claims):
        raise ValueError("The selected claim is no longer current.")


def _confirms_held_fact(held: dict, record: SourceRecord) -> bool:
    from .verifier import verify_cv, _normalise
    context = held.get("claim_context") or {}
    lines = []
    if any(context.values()):
        lines = ["PROFESSIONAL EXPERIENCE", f"Organization: {context.get('organization', '')} | Title: {context.get('title', '')} | Period: {context.get('dates', '')}"]
    category = held["category"]
    if category in {"exclusion", "coverage"}:
        return False
    if category == "skill":
        lines.append("SKILLS")
    elif category == "experience" and not lines:
        lines.append("PROFESSIONAL EXPERIENCE")
    label = {"company": "Organization: ", "title": "Title: ", "date": "Period: "}.get(category, "")
    lines.append(label + held["value"])
    checked = verify_cv("\n".join(lines), [record], strict=True)
    return checked.passed and any(claim.category == held["category"] and _normalise(claim.value) == _normalise(held["value"]) and claim.verified for claim in checked.claims)


def _confirmation_context(snapshot: dict, verification) -> dict | None:
    if snapshot.get("claim_context"):
        return snapshot
    from .verifier import _normalise
    matches = [claim for claim in verification.claims if claim.category == snapshot["category"] and _normalise(claim.value) == _normalise(snapshot["value"])]
    located = [claim for claim in matches if claim.line_number == snapshot.get("line_number")]
    candidates = located or matches
    contexts = {tuple((claim.claim_context or {}).get(name, "") for name in ("organization", "title", "dates")) for claim in candidates}
    if len(contexts) != 1:
        return None
    return {**snapshot, "claim_context": candidates[0].claim_context}


def _same_fact(left: dict, right: dict) -> bool:
    from .verifier import _normalise, _orgs_match, _titles_match, _dates_match
    if left["category"] != right["category"]:
        return False
    matcher = {"company": _orgs_match, "title": _titles_match, "date": _dates_match}.get(left["category"])
    if left["category"] == "title":
        return matcher(_title_value(left["value"]), _title_value(right["value"]))
    return matcher(left["value"], right["value"]) if matcher else _normalise(left["value"]) == _normalise(right["value"])


def _title_value(value: str) -> str:
    from .language import canonical_line
    return re.sub(r"^(?:title|role|position)\s*:\s*", "", canonical_line(value), flags=re.I).strip()


def _same_context(left: dict, right: dict) -> bool:
    from .verifier import _orgs_match, _titles_match, _dates_match
    left_context = left.get("claim_context") or {}
    right_context = right.get("claim_context") or {}
    for name, matcher in (("organization", _orgs_match), ("title", _titles_match), ("dates", _dates_match)):
        left_value, right_value = left_context.get(name, ""), right_context.get(name, "")
        if name == "title":
            left_value, right_value = _title_value(left_value), _title_value(right_value)
        if not left_value and not right_value:
            continue
        if not left_value or not right_value or not matcher(left_value, right_value):
            return False
    return True


def enforce_review_holds(verification, history: list[dict], active_records: list[SourceRecord] | None = None) -> None:
    holds = []
    active_ids = {record.record_id for record in active_records or [] if is_candidate_evidence(record)}
    for event in history:
        snapshot = event.get("claim")
        if not snapshot:
            continue
        if event["action"] == "unresolved":
            holds = [hold for hold in holds if not (_same_fact(hold["claim"], snapshot) and _same_context(hold["claim"], snapshot))]
            holds.append({"claim": snapshot, "resolved_contexts": []})
            continue
        if event["action"] not in {"ocr", "evidence"}:
            continue
        snapshot = _confirmation_context(snapshot, verification)
        if snapshot is None:
            continue
        record = SourceRecord.from_dict(event.get("record"))
        if record.record_id not in active_ids:
            continue
        remaining = []
        for hold in holds:
            held = hold["claim"]
            if not _same_fact(held, snapshot):
                remaining.append(hold)
                continue
            legacy = not any((held.get("claim_context") or {}).values())
            if legacy and any((snapshot.get("claim_context") or {}).values()):
                if _confirms_held_fact(snapshot, record):
                    hold["resolved_contexts"].append(snapshot)
                remaining.append(hold)
            elif not _same_context(held, snapshot) or not _confirms_held_fact(held, record):
                remaining.append(hold)
        holds = remaining
    for claim in verification.claims:
        current = {"category": claim.category, "value": claim.value, "claim_context": claim.claim_context}
        for hold in holds:
            held = hold["claim"]
            if not _same_fact(held, current):
                continue
            legacy = not any((held.get("claim_context") or {}).values())
            resolved = any(_same_context(context, current) for context in hold["resolved_contexts"])
            if (legacy and not resolved) or (not legacy and _same_context(held, current)):
                claim.verified = False
                claim.reason = "Reviewer marked this fact unresolved; correct it or provide confirmed evidence."
                verification.passed = False
                break
    verification.hallucinations = [claim for claim in verification.claims if not claim.verified]
