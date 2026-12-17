from __future__ import annotations

import json
import sys
from dataclasses import asdict

from cv_engine.provenance import (
    ExtractionMethod,
    SourceCoordinates,
    SourceRecord,
    SourceRole,
    compute_content_hash,
    compute_source_revision,
    generate_record_id,
)
from cv_engine.verifier import generate_verification_report_md, verify_cv


def evidence_record(text: str) -> SourceRecord:
    coordinates = SourceCoordinates(line_start=1, line_end=max(1, len(text.splitlines())), section_heading="Dossier profile snapshot")
    filename, role = "dossier-profile-snapshot.md", SourceRole.CANDIDATE_MATERIAL.value
    identity = generate_record_id(source_file=filename, source_role=role, coordinates=coordinates, text=text)
    return SourceRecord(record_id=identity, source_role=role, source_file=filename, content_hash=compute_content_hash(text), text=text,
                        extraction_method=ExtractionMethod.NATIVE_TEXT.value, coordinates=coordinates,
                        notes="Owner-maintained Dossier data; no independent real-world qualification verification.")


def review(request: dict) -> dict:
    original, proposed = request["sourceText"], request["draftText"]
    if not isinstance(original, str) or not isinstance(proposed, str) or not original.strip() or not proposed.strip():
        raise ValueError("Supply the factual source and proposed draft text.")
    records = [evidence_record(original)]
    report = verify_cv(proposed, records, strict=True, source_revision=compute_source_revision(records),
                       draft_revision=compute_content_hash(proposed), target_role=request.get("role", ""))
    return {"passed": report.passed, "coverageOk": report.coverage_ok, "claimsChecked": len(report.claims),
            "claimsMatched": sum(claim.verified for claim in report.claims), "needsReview": len(report.hallucinations),
            "reportMarkdown": generate_verification_report_md(report), "report": asdict(report),
            "limitation": "Deterministic source matching; this does not certify real-world truth or approve an application."}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    raw = sys.stdin.buffer.read(1024 * 1024 + 1)
    if len(raw) > 1024 * 1024:
        raise ValueError("The Studio review packet exceeds 1 MB.")
    json.dump(review(json.loads(raw)), sys.stdout, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
