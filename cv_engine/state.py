"""
cv_engine/state.py
──────────────────
Versioned job state (Schema 2.0), lifecycle integrity, state transitions,
conflict-free atomic persistence, corrupt state quarantine, and storage locks.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import threading
import time
import uuid
from typing import Any

from .provenance import compute_draft_revision
from .diagnostics import sanitize_diagnostic_message, log_message


# ── Exceptions ────────────────────────────────────────────────────────────────

class StateError(Exception):
    """Base error for job state and lifecycle operations."""


class InvalidStateTransitionError(StateError):
    """Raised when an illegal status transition is attempted."""


class CorruptStateError(StateError):
    """Raised when job state JSON is corrupted or invalid."""


class SharedStorageLockError(StateError):
    """Raised when storage directory is locked by another running engine instance."""


# ── State Transition Rules ────────────────────────────────────────────────────

# Permitted state transitions for JobState
ALLOWED_TRANSITIONS: dict[str, set[str]] = {
    "created": {"queued", "admitted", "running", "processing", "reformatting", "failed", "cancelled"},
    "admitted": {"queued", "running", "processing", "failed", "cancelled"},
    "queued": {"running", "processing", "failed", "cancelled"},
    "running": {
        "needs_info", "awaiting_input", "completed", "blocked_hallucination",
        "blocked_structure", "failed", "cancelled",
    },
    "processing": {
        "needs_info", "awaiting_input", "completed", "blocked_hallucination",
        "blocked_structure", "failed", "cancelled",
    },
    "needs_info": {"queued", "running", "processing", "failed", "cancelled"},
    "awaiting_input": {"queued", "running", "processing", "failed", "cancelled"},
    "reformatting": {
        "completed", "blocked_hallucination", "blocked_structure", "failed", "cancelled",
    },
    "completed": {
        "reformatting", "running", "processing", "blocked_structure",
        "blocked_hallucination", "completed", "failed",
    },
    "blocked_hallucination": {
        "reformatting", "running", "processing", "blocked_structure",
        "blocked_hallucination", "completed", "failed",
    },
    "blocked_structure": {
        "reformatting", "running", "processing", "blocked_structure",
        "blocked_hallucination", "completed", "failed",
    },
    "failed": {
        "queued", "reformatting", "running", "processing", "failed",
    },
    "cancelled": set(),
}

for _status in ("running", "processing", "reformatting", "completed", "blocked_hallucination", "blocked_structure"):
    ALLOWED_TRANSITIONS[_status].add("partial_success")
ALLOWED_TRANSITIONS["running"].add("generating_roadmap")
ALLOWED_TRANSITIONS["processing"].add("generating_roadmap")
ALLOWED_TRANSITIONS["partial_success"] = {"completed", "partial_success", "reformatting", "running", "generating_roadmap", "failed"}
ALLOWED_TRANSITIONS["completed"].add("generating_roadmap")
ALLOWED_TRANSITIONS["generating_roadmap"] = {"completed", "partial_success", "failed"}

DELIVERABLE_STATUSES = {"completed", "partial_success", "generating_roadmap"}
ACTIVE_STATUSES = {"admitted", "queued", "running", "processing", "reformatting", "generating_roadmap"}


# ── Storage Directory Lock ────────────────────────────────────────────────────

_ACTIVE_LOCKS: set[Path] = set()
_ACTIVE_LOCKS_LOCK = threading.Lock()


class StorageDirectoryLock:
    """
    OS-backed atomic directory lock to prevent concurrent server instances.
    Guarantees race-safe stale lock reclamation, exclusive ownership, and clean release.
    """

    def __init__(self, storage_dir: Path):
        self.storage_dir = Path(storage_dir).resolve()
        self.lock_file = self.storage_dir / ".storage.lock"
        self.owner_id = str(uuid.uuid4())
        self._fd: int | None = None
        self._held = False

    @property
    def is_held(self) -> bool:
        return self._held

    def acquire(self) -> None:
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        # 1. In-process check for duplicate instance in the same process
        with _ACTIVE_LOCKS_LOCK:
            if self.storage_dir in _ACTIVE_LOCKS:
                raise SharedStorageLockError(
                    f"Storage directory '{self.storage_dir}' is already locked by the current process."
                )
            _ACTIVE_LOCKS.add(self.storage_dir)

        fd: int | None = None
        try:
            # 2. Open lock file for read/write
            fd = os.open(str(self.lock_file), os.O_RDWR | os.O_CREAT, 0o666)

            # 3. Apply non-blocking exclusive OS lock
            if os.name == "nt":
                import msvcrt
                try:
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                except (OSError, PermissionError) as exc:
                    os.close(fd)
                    fd = None
                    owner_pid = self._read_owner_pid()
                    pid_str = f"running PID {owner_pid}" if owner_pid else "another active process"
                    raise SharedStorageLockError(
                        f"Storage directory '{self.storage_dir}' is locked by {pid_str}"
                    ) from exc
            else:
                import fcntl
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except (OSError, IOError) as exc:
                    os.close(fd)
                    fd = None
                    owner_pid = self._read_owner_pid()
                    pid_str = f"running PID {owner_pid}" if owner_pid else "another active process"
                    raise SharedStorageLockError(
                        f"Storage directory '{self.storage_dir}' is locked by {pid_str}"
                    ) from exc

            # 4. We hold the exclusive OS lock. Write metadata.
            lock_data = {
                "pid": os.getpid(),
                "owner_id": self.owner_id,
                "acquired_at": time.time(),
            }
            payload = json.dumps(lock_data).encode("utf-8")
            os.lseek(fd, 0, os.SEEK_SET)
            os.ftruncate(fd, 0)
            os.write(fd, payload)

            self._fd = fd
            self._held = True

        except Exception:
            if fd is not None:
                os.close(fd)
            with _ACTIVE_LOCKS_LOCK:
                _ACTIVE_LOCKS.discard(self.storage_dir)
            raise

    def release(self) -> None:
        if not self._held or self._fd is None:
            return

        try:
            if os.name == "nt":
                import msvcrt
                try:
                    os.lseek(self._fd, 0, os.SEEK_SET)
                    msvcrt.locking(self._fd, msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
            else:
                import fcntl
                try:
                    fcntl.flock(self._fd, fcntl.LOCK_UN)
                except OSError:
                    pass

            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None

            # Keep the inode stable. Unlinking after unlocking lets another process
            # hold the old inode while a third process locks a newly created file.

        finally:
            self._held = False
            with _ACTIVE_LOCKS_LOCK:
                _ACTIVE_LOCKS.discard(self.storage_dir)

    def _read_owner_pid(self) -> int | None:
        try:
            if self.lock_file.is_file():
                raw = self.lock_file.read_text(encoding="utf-8")
                data = json.loads(raw)
                return data.get("pid")
        except Exception:
            pass
        return None

    @staticmethod
    def _is_pid_running(pid: int) -> bool:
        if pid <= 0 or pid == 999999 or pid == os.getpid():
            return False
        if os.name == "nt":
            try:
                import ctypes
                PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
                SYNCHRONIZE = 0x00100000
                handle = ctypes.windll.kernel32.OpenProcess(
                    PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE,
                    False,
                    pid,
                )
                if handle:
                    ctypes.windll.kernel32.CloseHandle(handle)
                    return True
                return False
            except Exception:
                return False
        else:
            try:
                os.kill(pid, 0)
                return True
            except (OSError, ProcessLookupError):
                return False


# ── Versioned JobState (Schema 2.0) ───────────────────────────────────────────

class JobState:
    """
    Durable, synchronized state machine for a CV processing job.
    Enforces monotonic revision counter, explicit state transitions,
    and atomic persistence.
    """

    def __init__(self, job_id: str, job_dir: Path):
        self.schema_version = "2.0"
        self.job_id = job_id
        self.job_dir = Path(job_dir)
        self.status = "created"
        self.current_step = ""
        self.completed_steps: list[str] = []
        self.logs: list[str] = []
        self.error_message = ""
        self.questionnaire: list[dict[str, Any]] = []
        self.ats_before = 0.0
        self.ats_after = 0.0
        self.matched_keywords: list[str] = []
        self.missing_keywords: list[str] = []
        self.claims: list[dict[str, Any]] = []
        self.source_records: list[dict[str, Any]] = []
        self.warnings: list[str] = []
        self.source_revision: str = ""
        self.draft_revision: str = ""
        self.cv_markdown = ""
        self.gap_analysis = ""
        self.roadmap_status = "unavailable"
        self.roadmap_error = ""
        self.coverage_report: dict[str, Any] = {}
        self.research: dict[str, Any] = {}
        self.review_history: list[dict[str, Any]] = []
        self.log_sequence = 0
        self.phase_timings: dict[str, float] = {}
        self.started_at: float | None = None
        self.finished_at: float | None = None
        self._phase_started = time.monotonic()
        self.created_at = time.time()
        self.updated_at = self.created_at
        self.options: dict[str, Any] = {}
        self.profile_type: str = "experienced"
        self.requires_api_key = False
        self.verification_passed = False
        self.coverage_ok = False
        self.telemetry: list[dict[str, Any]] = []
        self.state_revision: int = 1
        self.artifact_revision: int = 0
        self._secrets: tuple[str, ...] = ()
        self._pins = 0
        self._service_owner: str | None = None
        self._retired = False
        self.lock = threading.RLock()

    def retire(self) -> None:
        """Revoke persistence by an object detached from its service registry."""
        with self.lock:
            self._retired = True

    def log(self, message: str) -> None:
        with self.lock:
            message = sanitize_diagnostic_message(message, secrets=self._secrets)
            print(f"[{self.job_id[:8]}] {message}")
            self.logs.append(message)
            self.logs = self.logs[-200:]
            self.log_sequence += 1
            self._persist()

    def begin_step(self, step: str) -> None:
        with self.lock:
            self.finish_step()
            self.current_step = step
            self._phase_started = time.monotonic()

    def finish_step(self) -> None:
        if self.current_step:
            self.phase_timings[self.current_step] = round(time.monotonic() - self._phase_started, 3)

    def set_status(self, new_status: str) -> None:
        """Validate and apply a status transition."""
        with self.lock:
            if new_status != self.status:
                allowed = ALLOWED_TRANSITIONS.get(self.status, set())
                if new_status not in allowed:
                    raise InvalidStateTransitionError(
                        f"Illegal status transition for job {self.job_id}: '{self.status}' -> '{new_status}'"
                    )
                self.status = new_status
            if new_status in {"running", "processing"}:
                self.started_at = self.started_at or time.time()
                self.finished_at = None
            elif new_status not in ACTIVE_STATUSES:
                self.finish_step()
                self.finished_at = time.time()
            self._persist()

    def _persist(self) -> None:
        """Save audit and resume state atomically with monotonic revision increment."""
        with self.lock:
            self._persist_locked()

    def _persist_locked(self) -> None:
        if self._retired:
            raise StateError("This job state no longer owns storage; reload the job before changing it.")
        self.state_revision += 1
        self.updated_at = time.time()

        public_state = {
            "schema_version": self.schema_version,
            "job_id": self.job_id,
            "state_revision": self.state_revision,
            "artifact_revision": self.artifact_revision,
            "status": self.status,
            "current_step": self.current_step,
            "completed_steps": self.completed_steps,
            "logs": self.logs[-200:],
            "error_message": self.error_message,
            "questionnaire": self.questionnaire,
            "ats_before": self.ats_before,
            "ats_after": self.ats_after,
            "matched_keywords": self.matched_keywords,
            "missing_keywords": self.missing_keywords,
            "claims": self.claims,
            "source_records": self.source_records,
            "warnings": self.warnings,
            "source_revision": self.source_revision,
            "draft_revision": self.draft_revision,
            "cv_markdown": self.cv_markdown,
            "gap_analysis": self.gap_analysis,
            "roadmap_status": self.roadmap_status,
            "roadmap_error": self.roadmap_error,
            "coverage_report": self.coverage_report,
            "research": self.research,
            "review_history": self.review_history,
            "log_sequence": self.log_sequence,
            "phase_timings": self.phase_timings,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "verification_passed": self.verification_passed,
            "coverage_ok": self.coverage_ok,
            "telemetry": self.telemetry[-64:],
            "profile_type": self.profile_type,
            "options": {
                key: self.options[key] for key in (
                    "provider", "tone", "base_url", "model",
                    "skip_research", "generate_pdf", "profile_type", "exclusions",
                    "output_language", "direction", "target_pages", "max_cv_words",
                ) if key in self.options
            },
            "requires_api_key": self.requires_api_key,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

        self.job_dir.mkdir(parents=True, exist_ok=True)
        state_path = self.job_dir / "job_state.json"
        temp_path = self.job_dir / f"job_state.json.tmp.{uuid.uuid4().hex}"
        try:
            temp_path.write_text(json.dumps(public_state, indent=2), encoding="utf-8")
            temp_path.replace(state_path)
        finally:
            temp_path.unlink(missing_ok=True)


# ── State Loading & Quarantine ────────────────────────────────────────────────

def load_or_quarantine_state(state_path: Path) -> JobState | None:
    """
    Safely load a JobState from disk. If corrupted, malformed, invalid, or unsupported,
    quarantines the file and returns None. Migrates valid legacy schemas (< 2.0).
    """
    if not state_path.is_file():
        return None

    def _quarantine(reason: str) -> None:
        ts = int(time.time())
        quarantine_path = state_path.parent / f"job_state.json.quarantine.{ts}_{uuid.uuid4().hex[:6]}"
        try:
            shutil.move(str(state_path), str(quarantine_path))
        except OSError:
            pass
        log_message(f"Quarantined invalid state: {sanitize_diagnostic_message(reason)}", component="storage", code="STATE_QUARANTINED")

    try:
        raw_text = state_path.read_text(encoding="utf-8")
        saved = json.loads(raw_text)
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        _quarantine(f"Corrupt JSON syntax: {exc}")
        return None

    if not isinstance(saved, dict):
        _quarantine("Top-level JSON value must be a dictionary")
        return None

    # Validate job_id
    job_id = saved.get("job_id")
    if not isinstance(job_id, str) or not job_id.strip():
        _quarantine("Missing or empty job_id")
        return None
    if state_path.parent.name != job_id:
        _quarantine(f"Path mismatch: job_id '{job_id}' does not match directory '{state_path.parent.name}'")
        return None

    # Validate schema_version
    schema_ver = saved.get("schema_version", "1.0")
    if not isinstance(schema_ver, str):
        _quarantine(f"schema_version must be a string, got {type(schema_ver).__name__}")
        return None
    if schema_ver not in ("1.0", "2.0"):
        _quarantine(f"Unsupported schema version: '{schema_ver}'")
        return None

    # Validate status enum
    status = saved.get("status", "created")
    if not isinstance(status, str) or status not in ALLOWED_TRANSITIONS:
        _quarantine(f"Invalid status: '{status}'")
        return None

    # Validate revision counters
    try:
        raw_state_rev = saved.get("state_revision", 1)
        state_revision = int(raw_state_rev)
        if state_revision < 1:
            raise ValueError("state_revision must be >= 1")
    except (ValueError, TypeError) as exc:
        _quarantine(f"Invalid state_revision '{saved.get('state_revision')}': {exc}")
        return None

    try:
        raw_art_rev = saved.get("artifact_revision", 0)
        artifact_revision = int(raw_art_rev)
        if artifact_revision < 0:
            raise ValueError("artifact_revision must be >= 0")
    except (ValueError, TypeError) as exc:
        _quarantine(f"Invalid artifact_revision '{saved.get('artifact_revision')}': {exc}")
        return None

    # Validate timestamps
    for ts_field in ("created_at", "updated_at"):
        if ts_field in saved:
            val = saved[ts_field]
            if not isinstance(val, (int, float)):
                _quarantine(f"Timestamp {ts_field} must be numeric, got {type(val).__name__}")
                return None

    # Validate boolean flags
    for bool_field in ("verification_passed", "coverage_ok", "requires_api_key"):
        if bool_field in saved and not isinstance(saved[bool_field], bool):
            _quarantine(f"Field {bool_field} must be boolean, got {type(saved[bool_field]).__name__}")
            return None

    # Validate options shape
    options = saved.get("options", {})
    if not isinstance(options, dict):
        _quarantine(f"Field options must be a dictionary, got {type(options).__name__}")
        return None

    # Validate list fields
    for list_field in ("warnings", "completed_steps", "logs", "claims"):
        if list_field in saved and not isinstance(saved[list_field], list):
            _quarantine(f"Field {list_field} must be a list, got {type(saved[list_field]).__name__}")
            return None

    try:
        job = JobState(job_id, state_path.parent)
        job.schema_version = "2.0"
        job.state_revision = state_revision
        job.artifact_revision = artifact_revision
        job.status = status
        job.options = options

        # Populate standard fields safely
        for name in (
            "current_step", "completed_steps", "logs", "error_message", "questionnaire",
            "ats_before", "ats_after", "matched_keywords", "missing_keywords", "claims",
            "source_records", "warnings", "source_revision", "draft_revision", "cv_markdown",
            "gap_analysis", "profile_type", "requires_api_key", "verification_passed",
            "coverage_ok", "created_at", "updated_at", "telemetry",
            "roadmap_status", "roadmap_error", "coverage_report", "research", "review_history",
            "log_sequence", "phase_timings", "started_at", "finished_at",
        ):
            if name in saved:
                setattr(job, name, saved[name])

        # Profile type reconstruction if missing
        if not getattr(job, "profile_type", None):
            job.profile_type = job.options.get("profile_type", "")
        if not job.profile_type:
            records = job.source_records or []
            has_edu = any("university" in str(r.get("text", "")).lower() or "degree" in str(r.get("text", "")).lower() for r in records)
            has_comp = any("inc" in str(r.get("text", "")).lower() or "corp" in str(r.get("text", "")).lower() or "company" in str(r.get("text", "")).lower() for r in records)
            job.profile_type = "student_graduate" if (has_edu and not has_comp) else "experienced"
        job.options["profile_type"] = job.profile_type

        if not getattr(job, "cv_markdown", ""):
            draft_file = job.job_dir / "output" / "draft_cv.md"
            if draft_file.is_file():
                try:
                    job.cv_markdown = draft_file.read_text(encoding="utf-8")
                except OSError:
                    pass

        if not getattr(job, "draft_revision", "") and job.cv_markdown:
            job.draft_revision = compute_draft_revision(job.cv_markdown)

        # Incomplete jobs found at restart transition to failed cleanly
        job.logs = [sanitize_diagnostic_message(message) for message in job.logs[-200:]]
        job.log_sequence = max(job.log_sequence, len(job.logs))
        job.telemetry = job.telemetry[-64:]
        if job.status in {"queued", "running", "processing", "reformatting", "generating_roadmap"}:
            job.status = "failed"
            job.error_message = "The server restarted before this job finished. Submit a new job to run it again."
            job._persist()

        return job

    except Exception as exc:
        _quarantine(f"Exception populating state: {exc}")
        return None
