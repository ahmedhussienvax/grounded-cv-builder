"""
cv_engine/artifacts.py
──────────────────────
Atomic, versioned artifact publication and revision manifest management.
Guarantees clean release of deliverables, SHA-256 integrity, and immutable past revisions.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time
import uuid
from typing import Any


FINAL_DELIVERABLES: frozenset[str] = frozenset({
    "cv_tailored.docx",
    "cv_tailored.pdf",
    "cv_tailored.md",
    "gap_analysis.md",
})

REVIEW_DELIVERABLES: frozenset[str] = frozenset({
    "draft_cv.md",
    "verification_report.md",
    "source_records.json",
    "manifest.json",
    "evidence_reviews.json",
    "original_sources.json",
})


def compute_file_sha256(file_path: Path) -> str:
    """Compute the SHA-256 hexadecimal digest of a file."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def compute_bytes_sha256(data: bytes) -> str:
    """Compute the SHA-256 hexadecimal digest of bytes in memory."""
    return hashlib.sha256(data).hexdigest()


@dataclass
class ArtifactEntry:
    filename: str
    sha256: str
    size_bytes: int
    downloadable: bool
    relative_path: str


@dataclass
class ArtifactManifest:
    """Manifest describing a published revision of job deliverables with revision-bound audit data (Finding 1)."""
    job_id: str
    artifact_revision: int
    state_revision: int
    source_revision: str
    draft_revision: str
    verification_passed: bool
    structural_valid: bool
    blocking_issues: list[str] = field(default_factory=list)
    exclusion_issues: list[str] = field(default_factory=list)
    pdf_outcome: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, dict[str, Any]] = field(default_factory=dict)
    published_at: float = field(default_factory=time.time)
    schema_version: str = "1.0"
    # Revision-bound audit and coverage data (Finding 1)
    claims: list[dict[str, Any]] = field(default_factory=list)
    ats_before: float = 0.0
    ats_after: float = 0.0
    matched_keywords: list[str] = field(default_factory=list)
    missing_keywords: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    legacy_audit_unavailable: bool = False
    audit_context: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def deliverables_available(self) -> bool:
        return (
            self.verification_passed and self.structural_valid
            and not self.blocking_issues and not self.exclusion_issues
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ArtifactManifest:
        """Strictly validate schema, types, release flags, and artifact entries (Finding 2)."""
        if not isinstance(data, dict):
            raise ValueError("Manifest data must be a dictionary")
        schema_version = data.get("schema_version")
        if schema_version != "1.0":
            raise ValueError(f"Unsupported manifest schema_version: '{schema_version}'")
        job_id = data.get("job_id")
        if not isinstance(job_id, str) or not job_id.strip():
            raise ValueError("Invalid or missing job_id in manifest")

        art_rev = data.get("artifact_revision")
        if type(art_rev) is not int or art_rev < 1:
            raise ValueError(f"Invalid artifact_revision: {art_rev}")

        state_rev = data.get("state_revision")
        if type(state_rev) is not int or state_rev < 1:
            raise ValueError(f"Invalid state_revision: {state_rev}")

        ver_passed = data.get("verification_passed")
        if type(ver_passed) is not bool:
            raise ValueError(f"verification_passed must be strict boolean, got {type(ver_passed).__name__}")

        struct_valid = data.get("structural_valid")
        if type(struct_valid) is not bool:
            raise ValueError(f"structural_valid must be strict boolean, got {type(struct_valid).__name__}")

        blocking_issues = data.get("blocking_issues")
        if not isinstance(blocking_issues, list) or not all(isinstance(x, str) for x in blocking_issues):
            raise ValueError("blocking_issues must be a list of strings")

        exclusion_issues = data.get("exclusion_issues")
        if not isinstance(exclusion_issues, list) or not all(isinstance(x, str) for x in exclusion_issues):
            raise ValueError("exclusion_issues must be a list of strings")

        raw_artifacts = data.get("artifacts")
        if not isinstance(raw_artifacts, dict):
            raise ValueError("artifacts must be a dictionary")

        validated_artifacts: dict[str, dict[str, Any]] = {}
        for fname, entry in raw_artifacts.items():
            if not isinstance(fname, str) or not isinstance(entry, dict):
                raise ValueError(f"Invalid artifact entry for {fname}")
            if "/" in fname or "\\" in fname or Path(fname).name != fname or fname in {"", ".", ".."}:
                raise ValueError("Artifact filename must be a plain filename")
            if entry.get("filename") != fname:
                raise ValueError("Artifact filename does not match its manifest key")
            sha = entry.get("sha256")
            if not isinstance(sha, str) or len(sha) != 64 or not all(c in "0123456789abcdefABCDEF" for c in sha):
                raise ValueError(f"Invalid sha256 for artifact {fname}")
            size = entry.get("size_bytes")
            if type(size) is not int or size < 0:
                raise ValueError(f"Invalid size_bytes for artifact {fname}")
            downloadable = entry.get("downloadable")
            if type(downloadable) is not bool:
                raise ValueError(f"downloadable must be strict boolean for artifact {fname}")
            rel_path = entry.get("relative_path")
            if rel_path != f"revisions/rev_{art_rev}/{fname}":
                raise ValueError(f"Invalid or unsafe relative_path for artifact {fname}")
            validated_artifacts[fname] = {
                "filename": fname,
                "sha256": sha,
                "size_bytes": size,
                "downloadable": downloadable,
                "relative_path": rel_path,
            }

        # Revision-bound audit data (Finding 1)
        raw_claims = data.get("claims", [])
        if not isinstance(raw_claims, list):
            raise ValueError("claims must be a list")
        if not all(isinstance(c, dict) for c in raw_claims):
            raise ValueError("Every claim must be a dictionary")
        validated_claims = [dict(c) for c in raw_claims]

        ats_before = data.get("ats_before", 0.0)
        if type(ats_before) not in (int, float) or not math.isfinite(ats_before):
            raise ValueError("ats_before must be finite numeric data")
        ats_after = data.get("ats_after", 0.0)
        if type(ats_after) not in (int, float) or not math.isfinite(ats_after):
            raise ValueError("ats_after must be finite numeric data")

        matched_keywords = data.get("matched_keywords", [])
        if not isinstance(matched_keywords, list) or not all(isinstance(x, str) for x in matched_keywords):
            raise ValueError("matched_keywords must be a list of strings")
        missing_keywords = data.get("missing_keywords", [])
        if not isinstance(missing_keywords, list) or not all(isinstance(x, str) for x in missing_keywords):
            raise ValueError("missing_keywords must be a list of strings")
        warnings = data.get("warnings", [])
        if not isinstance(warnings, list) or not all(isinstance(x, str) for x in warnings):
            raise ValueError("warnings must be a list of strings")

        audit_unavailable = data.get("legacy_audit_unavailable", "claims" not in data)
        if type(audit_unavailable) is not bool:
            raise ValueError("legacy_audit_unavailable must be boolean")

        audit_context = data.get("audit_context", {})
        if not isinstance(audit_context, dict) or set(audit_context) - {"coverage_report", "roadmap_status", "review_history", "research"}:
            raise ValueError("Invalid revision audit context")
        for name, expected in (("coverage_report", dict), ("roadmap_status", str), ("review_history", list), ("research", dict)):
            if name in audit_context and not isinstance(audit_context[name], expected):
                raise ValueError("Invalid revision audit field: " + name)

        return cls(
            schema_version=schema_version,
            audit_context=dict(audit_context),
            job_id=job_id,
            artifact_revision=art_rev,
            state_revision=state_rev,
            source_revision=str(data.get("source_revision", "")),
            draft_revision=str(data.get("draft_revision", "")),
            verification_passed=ver_passed,
            structural_valid=struct_valid,
            blocking_issues=list(blocking_issues),
            exclusion_issues=list(exclusion_issues),
            pdf_outcome=dict(data.get("pdf_outcome", {}) if isinstance(data.get("pdf_outcome"), dict) else {}),
            artifacts=validated_artifacts,
            published_at=float(data.get("published_at", time.time())),
            claims=validated_claims,
            ats_before=float(ats_before),
            ats_after=float(ats_after),
            matched_keywords=list(matched_keywords),
            missing_keywords=list(missing_keywords),
            warnings=list(warnings),
            legacy_audit_unavailable=audit_unavailable,
        )


def load_manifest(output_dir: Path, revision: int | None = None) -> ArtifactManifest | None:
    """
    Load the manifest for a given revision, or the authoritative latest manifest if revision is None.
    Fail-closed: Returns None on corrupt, invalid, or unsupported manifests (Finding 2).
    Never bypasses invalid authoritative metadata by falling back to directory scanning.
    """
    output_dir = Path(output_dir)

    if revision is not None:
        rev_manifest = output_dir / "revisions" / f"rev_{revision}" / "manifest.json"
        if not rev_manifest.is_file():
            return None
        try:
            data = json.loads(rev_manifest.read_text(encoding="utf-8"))
            manifest = ArtifactManifest.from_dict(data)
            return manifest if manifest.artifact_revision == revision else None
        except Exception:
            # Finding 2: Invalid revision manifest fails closed (never falls back)
            return None

    # Finding 2: Authoritative top-level manifest
    top_manifest = output_dir / "manifest.json"
    if top_manifest.is_file():
        try:
            data = json.loads(top_manifest.read_text(encoding="utf-8"))
            return ArtifactManifest.from_dict(data)
        except Exception:
            # Finding 2: Present-but-invalid authoritative manifest MUST fail closed!
            # Do NOT fall back to scanning directory or loading an older revision!
            return None

    # An absent latest pointer is not authority to promote a directory to latest.
    # Explicit older-revision requests remain available without synthesizing a pointer.
    return None


def list_revisions(output_dir: Path) -> list[int]:
    """Return all published revision numbers in ascending order."""
    rev_dir = output_dir / "revisions"
    if not rev_dir.is_dir():
        return []
    revisions: list[int] = []
    for d in rev_dir.iterdir():
        if d.is_dir() and d.name.startswith("rev_"):
            try:
                rev_num = int(d.name.split("_", 1)[1])
                revisions.append(rev_num)
            except (ValueError, IndexError):
                continue
    return sorted(revisions)


def publish_revision(
    output_dir: Path,
    job_id: str,
    artifact_revision: int,
    state_revision: int,
    source_revision: str,
    draft_revision: str,
    verification_passed: bool,
    structural_valid: bool,
    blocking_issues: list[str],
    exclusion_issues: list[str],
    files_to_publish: dict[str, bytes | str | Path],
    pdf_outcome: dict[str, Any] | None = None,
    claims: list[dict[str, Any]] | None = None,
    ats_before: float | None = None,
    ats_after: float | None = None,
    matched_keywords: list[str] | None = None,
    missing_keywords: list[str] | None = None,
    warnings: list[str] | None = None,
    audit_context: dict[str, Any] | None = None,
) -> ArtifactManifest:
    """
    Atomically stage, validate, and publish a versioned revision of job deliverables.
    Allocates collision-free revisions without overwriting existing revision directories.
    Commits revision directory and pointer/manifest atomically.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    revisions_base = output_dir / "revisions"
    revisions_base.mkdir(exist_ok=True)

    # 1. Collision-free revision allocation (Finding 3: never overwrite existing revision directories)
    existing_revs = set(list_revisions(output_dir))
    target_rev = artifact_revision
    if target_rev in existing_revs or (revisions_base / f"rev_{target_rev}").exists():
        target_rev = max(existing_revs | {target_rev}) + 1

    # 2. Stage in revision-owned staging directory
    staging_token = uuid.uuid4().hex[:8]
    staging_dir = output_dir / f".staging_rev_{target_rev}_{staging_token}"
    staging_dir.mkdir(parents=True, exist_ok=True)

    try:
        artifacts_dict: dict[str, dict[str, Any]] = {}

        # Write each deliverable into staging
        for filename, content in files_to_publish.items():
            dest_file = staging_dir / filename
            if isinstance(content, bytes):
                dest_file.write_bytes(content)
            elif isinstance(content, str):
                dest_file.write_text(content, encoding="utf-8")
            elif isinstance(content, Path) and content.is_file():
                shutil.copy2(content, dest_file)
            else:
                continue

            file_size = dest_file.stat().st_size
            file_sha = compute_file_sha256(dest_file)
            is_final = filename in FINAL_DELIVERABLES
            downloadable = (not is_final) or (verification_passed and structural_valid)

            rel_path = f"revisions/rev_{target_rev}/{filename}"
            artifacts_dict[filename] = {
                "filename": filename,
                "sha256": file_sha,
                "size_bytes": file_size,
                "downloadable": downloadable,
                "relative_path": rel_path,
            }

        # 3. Create manifest in staging directory
        manifest = ArtifactManifest(
            job_id=job_id,
            artifact_revision=target_rev,
            state_revision=state_revision,
            source_revision=source_revision,
            draft_revision=draft_revision,
            verification_passed=verification_passed,
            structural_valid=structural_valid,
            blocking_issues=list(blocking_issues),
            exclusion_issues=list(exclusion_issues),
            pdf_outcome=dict(pdf_outcome or {}),
            artifacts=artifacts_dict,
            published_at=time.time(),
            claims=list(claims or []),
            ats_before=float(ats_before or 0.0),
            ats_after=float(ats_after or 0.0),
            matched_keywords=list(matched_keywords or []),
            missing_keywords=list(missing_keywords or []),
            warnings=list(warnings or []),
            audit_context=dict(audit_context or {}),
        )
        manifest_path = staging_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest.to_dict(), indent=2), encoding="utf-8")

        # 4. Commit revision directory atomically
        target_rev_dir = revisions_base / f"rev_{target_rev}"
        staging_dir.replace(target_rev_dir)

        # 5. Atomically commit top-level manifest and synchronize deliverables
        top_manifest_tmp = output_dir / f".manifest.json.tmp.{staging_token}"
        top_manifest_tmp.write_text(json.dumps(manifest.to_dict(), indent=2), encoding="utf-8")
        top_manifest_tmp.replace(output_dir / "manifest.json")

        # Synchronize top-level review deliverables
        for filename in REVIEW_DELIVERABLES - {"manifest.json"}:
            src = target_rev_dir / filename
            if src.is_file():
                shutil.copy2(src, output_dir / filename)
            else:
                (output_dir / filename).unlink(missing_ok=True)

        # Synchronize top-level final deliverables
        if verification_passed and structural_valid:
            for filename in FINAL_DELIVERABLES:
                src = target_rev_dir / filename
                if src.is_file():
                    shutil.copy2(src, output_dir / filename)
                else:
                    (output_dir / filename).unlink(missing_ok=True)
        else:
            for filename in FINAL_DELIVERABLES:
                (output_dir / filename).unlink(missing_ok=True)

        return manifest

    except Exception:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def get_artifact_file(
    output_dir: Path,
    filename: str,
    revision: int | None = None,
) -> tuple[Path | None, ArtifactManifest | None, bool]:
    """
    Locate an artifact file, verify manifest integrity (existence, size, SHA-256),
    and check downloadability release gates (Findings 1 & 2).
    Fail-closed: Returns (None, None, False) if manifest is missing/corrupt or integrity fails.
    Returns: (file_path, manifest, is_permitted)
    """
    output_dir = Path(output_dir)
    safe_name = os.path.basename(filename)
    manifest = load_manifest(output_dir, revision=revision)
    if manifest is None:
        # Fail closed: No valid manifest found for requested revision
        return None, None, False

    # 1. Require a valid manifest entry for the requested artifact (Finding 2)
    art_info = manifest.artifacts.get(safe_name)
    if not art_info or not isinstance(art_info, dict):
        # Unlisted files are strictly prohibited! Never serve unlisted files.
        return None, manifest, False

    expected_sha = art_info.get("sha256")
    expected_size = art_info.get("size_bytes")
    if not expected_sha or expected_size is None:
        return None, manifest, False

    # 2. Locate file in the published revision directory
    rev_num = manifest.artifact_revision
    target_dir = output_dir / "revisions" / f"rev_{rev_num}"
    file_path = target_dir / safe_name
    if not file_path.is_file():
        # Fail closed: Listed file missing from revision directory
        return None, manifest, False

    # 3. Enforce cryptographic integrity (size and SHA-256)
    try:
        actual_size = file_path.stat().st_size
        if actual_size != expected_size:
            # File size mismatch: tampered or truncated
            return None, manifest, False

        actual_sha = compute_file_sha256(file_path)
        if actual_sha != expected_sha:
            # File digest mismatch: corrupted or modified
            return None, manifest, False
    except OSError:
        return None, manifest, False

    # 4. Check downloadability release gates
    is_final = safe_name in FINAL_DELIVERABLES
    if is_final:
        # Final deliverables require passing verification and manifest downloadable flag
        permitted = bool(
            manifest.deliverables_available
            and art_info.get("downloadable", False)
        )
    else:
        # Review artifacts (draft_cv.md, verification_report.md, manifest.json, source_records.json)
        # are permitted when manifest integrity passes
        permitted = safe_name in REVIEW_DELIVERABLES and art_info.get("downloadable", False)

    return file_path, manifest, permitted
