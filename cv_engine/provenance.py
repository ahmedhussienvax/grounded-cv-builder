"""
cv_engine/provenance.py
───────────────────────
Shared typed contract for source records, provenance tracking, and evidence integrity (G02).

Defines stable, content-derived record identities and coordinates.
Enforces strict immutability, cryptographic content hashing, and record integrity validation.
Separates candidate evidence from job description, preference, and research context.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


class ProvenanceIntegrityError(ValueError):
    """Raised when an authoritative source records file is malformed, corrupted, or tampered with."""


class SourceRole(str, Enum):
    CANDIDATE_MATERIAL = "candidate_material"
    QUESTIONNAIRE_FACT = "questionnaire_fact"
    CORRECTION = "correction"
    JD = "jd"
    PREFERENCE = "preference"
    RESEARCH = "research"


class ExtractionMethod(str, Enum):
    NATIVE_TEXT = "native_text"
    OCR = "ocr"
    STRUCTURED_ANSWER = "structured_answer"
    USER_INPUT = "user_input"
    WEB_RESEARCH = "web_research"
    MANUAL_CORRECTION = "manual_correction"
    LEGACY_MIGRATION = "legacy_migration"


CANDIDATE_EVIDENCE_ROLES = {
    SourceRole.CANDIDATE_MATERIAL.value,
    SourceRole.QUESTIONNAIRE_FACT.value,
    SourceRole.CORRECTION.value,
}

NON_CANDIDATE_ROLES = {
    SourceRole.JD.value,
    SourceRole.PREFERENCE.value,
    SourceRole.RESEARCH.value,
}

VALID_ROLES = {r.value for r in SourceRole}
VALID_METHODS = {m.value for m in ExtractionMethod}


class CredentialStatus(str, Enum):
    HELD = "held"
    PENDING = "pending"
    EXPIRED = "expired"
    DENIED = "denied"
    UNCERTAIN = "uncertain"


class SkillStatus(str, Enum):
    AFFIRMED = "affirmed"
    NEGATED = "negated"
    UNCERTAIN = "uncertain"


@dataclass(frozen=True)
class ExperienceContext:
    entry_id: str = ""
    organization: str = ""
    title: str = ""
    dates: str = ""
    period: str = ""
    location: str = ""
    status: str = "historical"  # historical, active, target
    source_record_ids: tuple[str, ...] = ()
    accomplishments: tuple[str, ...] = ()
    metrics: tuple[str, ...] = ()
    is_ambiguous: bool = False
    ambiguity_reason: str = ""


# Alias for explicit entry-bound modeling (Finding 1)
ExperienceEntry = ExperienceContext


_PREFERENCE_KEYWORDS = (
    "do not want mentioned",
    "not want mentioned",
    "to avoid",
    "target job title",
    "target title",
    "target role",
    "target industry",
    "preference",
    "exclusion",
)


def is_preference_field(field_name: str) -> bool:
    """Return True if a questionnaire field represents a role preference, exclusion, or instruction."""
    clean = field_name.strip().lower().rstrip(":")
    if clean in {
        "what is your target job title?",
        "what is your target job title",
        "target job title",
        "target role",
        "anything you do not want mentioned on the cv?",
        "anything you do not want mentioned on the cv",
        "anything you do not want mentioned",
        "exclusions",
        "preferences",
        "target industry or company preferences?",
    }:
        return True
    return any(kw in clean for kw in _PREFERENCE_KEYWORDS)


def is_jd_field(field_name: str) -> bool:
    """Return True if a questionnaire field represents target job description content."""
    clean = field_name.strip().lower().rstrip(":")
    return clean in {"job description provided", "job description", "jd"} or "job description" in clean


@dataclass(frozen=True)
class SourceCoordinates:
    page_number: int | None = None  # 1-indexed page in PDF or paginated doc
    line_start: int | None = None   # 1-indexed line start within source
    line_end: int | None = None     # 1-indexed line end
    block_index: int | None = None  # 0-indexed block/paragraph sequence
    section_heading: str = ""       # enclosing section heading if detected

    def with_line_offset(self, offset: int) -> SourceCoordinates:
        """Return a new SourceCoordinates adjusted by a 0-indexed line offset within the block."""
        if self.line_start is not None:
            exact_line = self.line_start + offset
            return SourceCoordinates(
                page_number=self.page_number,
                line_start=exact_line,
                line_end=exact_line,
                block_index=self.block_index,
                section_heading=self.section_heading,
            )
        return self

    def format_location(self) -> str:
        parts: list[str] = []
        if self.page_number is not None:
            parts.append(f"Page {self.page_number}")
        if self.line_start is not None:
            if self.line_end is not None and self.line_end != self.line_start:
                parts.append(f"Lines {self.line_start}-{self.line_end}")
            else:
                parts.append(f"Line {self.line_start}")
        elif self.block_index is not None:
            parts.append(f"Block {self.block_index + 1}")
        if self.section_heading:
            parts.append(f"[{self.section_heading}]")
        return ", ".join(parts) if parts else "Location unspecified"


@dataclass(frozen=True)
class SourceRecord:
    record_id: str
    source_role: str
    source_file: str
    content_hash: str
    text: str
    extraction_method: str
    coordinates: SourceCoordinates | None = None
    extraction_warnings: tuple[str, ...] = ()
    is_machine_extracted: bool = False
    created_at: float = field(default_factory=time.time)
    parent_record_id: str | None = None
    author: str = ""
    notes: str = ""

    def __post_init__(self):
        # Enforce tuple for immutable extraction_warnings
        if isinstance(self.extraction_warnings, list):
            object.__setattr__(self, "extraction_warnings", tuple(self.extraction_warnings))
        # Automatically mark OCR extractions as machine-extracted
        if self.extraction_method == ExtractionMethod.OCR.value and not self.is_machine_extracted:
            object.__setattr__(self, "is_machine_extracted", True)

    @property
    def location_str(self) -> str:
        prefix = f"{self.source_file}: " if self.source_file else ""
        coord_str = self.coordinates.format_location() if self.coordinates else "General"
        if self.is_machine_extracted:
            coord_str += " (OCR)"
        if self.source_role == SourceRole.CORRECTION.value:
            coord_str += " (human correction/confirmation; original coordinates are the anchor)"
        return f"{prefix}{coord_str}"

    def location_at_line_offset(self, offset: int) -> str:
        """Report exact matching line location rather than entire block start."""
        prefix = f"{self.source_file}: " if self.source_file else ""
        if self.coordinates:
            coord_str = self.coordinates.with_line_offset(offset).format_location()
        else:
            coord_str = "General"
        if self.is_machine_extracted:
            coord_str += " (OCR)"
        if self.source_role == SourceRole.CORRECTION.value:
            coord_str += " (human correction/confirmation; original coordinates are the anchor)"
        return f"{prefix}{coord_str}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "source_role": self.source_role,
            "source_file": self.source_file,
            "content_hash": self.content_hash,
            "text": self.text,
            "extraction_method": self.extraction_method,
            "coordinates": asdict(self.coordinates) if self.coordinates else None,
            "extraction_warnings": list(self.extraction_warnings),
            "is_machine_extracted": self.is_machine_extracted,
            "created_at": self.created_at,
            "parent_record_id": self.parent_record_id,
            "author": self.author,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], validate: bool = True) -> SourceRecord:
        if not isinstance(data, dict):
            raise ProvenanceIntegrityError(f"Record item must be a dictionary, got {type(data).__name__}")
        try:
            coords_raw = data.get("coordinates")
            coords = SourceCoordinates(**coords_raw) if coords_raw else None
            rec = cls(
                record_id=data["record_id"],
                source_role=data["source_role"],
                source_file=data.get("source_file", ""),
                content_hash=data.get("content_hash", ""),
                text=data.get("text", ""),
                extraction_method=data.get("extraction_method", ExtractionMethod.NATIVE_TEXT.value),
                coordinates=coords,
                extraction_warnings=tuple(data.get("extraction_warnings", ())),
                is_machine_extracted=data.get("is_machine_extracted", False),
                created_at=data.get("created_at", 0.0),
                parent_record_id=data.get("parent_record_id"),
                author=data.get("author", ""),
                notes=data.get("notes", ""),
            )
        except (KeyError, TypeError) as exc:
            raise ProvenanceIntegrityError(f"Invalid source record structure: {exc}") from exc
        if validate:
            validate_record_integrity(rec)
        return rec


def validate_record_integrity(record: SourceRecord) -> None:
    """
    Validate record shape, identifiers, content hashes, and reference consistency.
    Fails closed if the record has been modified or corrupted.
    """
    if not isinstance(record.record_id, str) or not record.record_id.startswith("src-"):
        raise ProvenanceIntegrityError(f"Inconsistent source record: invalid record_id '{record.record_id}'")

    if record.source_role not in VALID_ROLES:
        raise ProvenanceIntegrityError(f"Inconsistent source record {record.record_id}: unknown role '{record.source_role}'")

    if record.extraction_method not in VALID_METHODS:
        raise ProvenanceIntegrityError(f"Inconsistent source record {record.record_id}: unknown method '{record.extraction_method}'")

    expected_hash = compute_content_hash(record.text)
    if record.content_hash != expected_hash:
        raise ProvenanceIntegrityError(
            f"Inconsistent source record {record.record_id}: content_hash mismatch "
            f"(expected {expected_hash}, recorded {record.content_hash})"
        )

    expected_id = generate_record_id(
        source_file=record.source_file,
        source_role=record.source_role,
        coordinates=record.coordinates,
        text=record.text,
    )
    legacy_seed = _legacy_record_seed(record.source_file, record.source_role, record.coordinates, record.text)
    legacy_id = "src-" + hashlib.sha256(legacy_seed.encode("utf-8")).hexdigest()[:12]
    if record.record_id not in {expected_id, legacy_id}:
        raise ProvenanceIntegrityError(
            f"Inconsistent source record {record.record_id}: record_id does not match "
            f"expected ID '{expected_id}' derived from content and coordinates"
        )

    if record.source_role == SourceRole.CORRECTION.value and not record.parent_record_id:
        raise ProvenanceIntegrityError(f"Correction record {record.record_id} is missing required parent_record_id reference")

    if record.parent_record_id is not None:
        if not isinstance(record.parent_record_id, str) or not record.parent_record_id.startswith("src-"):
            raise ProvenanceIntegrityError(
                f"Record {record.record_id} contains invalid parent reference '{record.parent_record_id}'"
            )


def compute_content_hash(data: bytes | str) -> str:
    """Return SHA-256 hex digest of file bytes or text string."""
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def compute_file_hash(path: Path) -> str:
    """Return SHA-256 hash of a file on disk."""
    if not path.is_file():
        return ""
    return compute_content_hash(path.read_bytes())


def generate_record_id(
    source_file: str,
    source_role: str,
    coordinates: SourceCoordinates | None,
    text: str,
) -> str:
    """
    Generate a deterministic, stable identifier for an extracted block.
    Unchanged inputs and extraction results produce identical IDs.
    Changed content produces a new identifiable revision.
    """
    seed = _legacy_record_seed(source_file, source_role, coordinates, text)
    if coordinates and coordinates.section_heading and all(getattr(coordinates, name) is None for name in ("page_number", "block_index", "line_start")):
        seed += "|field:" + coordinates.section_heading.strip().casefold()
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:12]
    return f"src-{digest}"


def _legacy_record_seed(source_file: str, source_role: str, coordinates: SourceCoordinates | None, text: str) -> str:
    clean_file = Path(source_file).name.lower()
    page = coordinates.page_number if coordinates and coordinates.page_number is not None else 0
    block = coordinates.block_index if coordinates and coordinates.block_index is not None else 0
    line = coordinates.line_start if coordinates and coordinates.line_start is not None else 0

    norm_text = " ".join(text.split()).strip()
    return f"{clean_file}|{source_role}|p{page}|b{block}|l{line}|{norm_text}"


def compute_source_revision(records: list[SourceRecord]) -> str:
    """
    Compute a deterministic revision hash across candidate evidence records.
    Excludes non-candidate records (JD, preferences, research).
    """
    candidate_records = [r for r in records if is_candidate_evidence(r)]
    candidate_records.sort(key=lambda r: r.record_id)
    parts = []
    for record in candidate_records:
        coordinates = record.coordinates
        named_field = coordinates.section_heading.strip().casefold() if coordinates and all(getattr(coordinates, name) is None for name in ("page_number", "block_index", "line_start")) else ""
        parts.append(f"{record.record_id}:{record.content_hash}" + (f":field:{named_field}" if named_field else ""))
    raw = "|".join(parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16] if raw else "empty"


def compute_draft_revision(draft_text: str) -> str:
    """Compute a deterministic revision hash for a draft CV text."""
    norm = "\n".join(line.rstrip() for line in draft_text.splitlines())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def is_candidate_evidence(record: SourceRecord) -> bool:
    """
    Explicit validation: only candidate material, questionnaire facts, and corrections
    participate in factual candidate evidence. JD, preferences, and research are strictly excluded.
    """
    return record.source_role in CANDIDATE_EVIDENCE_ROLES


def create_correction_record(
    parent: SourceRecord,
    corrected_text: str,
    author: str = "reviewer",
    notes: str = "",
) -> SourceRecord:
    """
    Represent human or client correction as an attributed new record without mutating
    the original evidence record or original uploaded files.
    """
    coords = parent.coordinates
    new_id = generate_record_id(
        source_file=parent.source_file,
        source_role=SourceRole.CORRECTION.value,
        coordinates=coords,
        text=corrected_text,
    )
    return SourceRecord(
        record_id=new_id,
        source_role=SourceRole.CORRECTION.value,
        source_file=parent.source_file,
        content_hash=compute_content_hash(corrected_text),
        text=corrected_text,
        extraction_method=ExtractionMethod.MANUAL_CORRECTION.value,
        coordinates=coords,
        is_machine_extracted=False,
        parent_record_id=parent.record_id,
        author=author,
        notes=notes,
    )


def serialize_records(records: list[SourceRecord]) -> list[dict[str, Any]]:
    return [r.to_dict() for r in records]


def deserialize_records(data: list[dict[str, Any]], validate: bool = True) -> list[SourceRecord]:
    if not isinstance(data, list):
        raise ProvenanceIntegrityError(f"Expected a list of source records, got {type(data).__name__}")
    records = [SourceRecord.from_dict(item, validate=validate) for item in data]
    return unique_source_records(records)


def unique_source_records(records: list[SourceRecord]) -> list[SourceRecord]:
    unique = {}
    for record in records:
        previous = unique.get(record.record_id)
        if previous:
            current_fields = record.to_dict()
            previous_fields = previous.to_dict()
            current_fields.pop("created_at", None)
            previous_fields.pop("created_at", None)
            if current_fields != previous_fields:
                raise ProvenanceIntegrityError("Conflicting source records share an identity; re-extract the original inputs.")
        else:
            unique[record.record_id] = record
    return list(unique.values())
