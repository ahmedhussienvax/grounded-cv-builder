"""
cv_engine/service.py
────────────────────
Transactional job admission, request staging, capacity management,
and idempotency tracking for CV Engine.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading
import time
import uuid
from typing import Any
from urllib.parse import urlsplit

from . import config
from .artifacts import publish_revision
from .ats import extract_jd_keywords, score_cv_against_jd
from .diagnostics import format_safe_error, sanitize_diagnostic_message
from .limits import IngestionLimits, safe_cert_filename, validate_docx_archive, validate_image_decode, validate_pdf_limits
from .pipeline import (
    _claim_to_dict,
    _job_config,
    _load_job_source_records,
    _load_original_source_records,
    _load_job_source_text,
    _remove_cv_deliverables,
    format_verified_cv,
    run_pipeline,
    generate_job_roadmap,
    job_audit_files,
    job_audit_context,
    update_draft_coverage,
)
from .provenance import (
    ProvenanceIntegrityError,
    SourceRole,
    compute_draft_revision,
    compute_source_revision,
    is_candidate_evidence,
    is_preference_field,
)
from .rewriter import validate_output_structure
from .state import (
    JobState,
    StorageDirectoryLock,
    load_or_quarantine_state,
)
from .transport import ParsedMultipart, UploadedFile
from .verifier import generate_verification_report_md, verify_cv
from .budget import JobBudget, set_job_budget, reset_job_budget
from .diagnostics import job_diagnostics
from .review import DraftVersion, ReviewChange, record_review, read_review_history, enforce_review_holds, validate_review_target


# ── Exceptions ────────────────────────────────────────────────────────────────

class ServiceError(Exception):
    """Base error for service operations."""


class QueueCapacityExceededError(ServiceError):
    """Raised when queue or active capacity is exhausted (HTTP 503)."""


class IdempotencyConflictError(ServiceError):
    """Raised when an Idempotency-Key is reused with different request payload (HTTP 409)."""


class JobNotFoundError(ServiceError):
    """Raised when job does not exist."""


class InvalidJobStateError(ServiceError):
    """Raised when a job is in an incompatible state for the requested operation."""


def _reservation_snapshot(job: JobState) -> dict[str, Any]:
    return {
        "status": job.status,
        "verification_passed": job.verification_passed,
        "coverage_ok": job.coverage_ok,
        "error_message": job.error_message,
        "logs": list(job.logs),
        "active_operation_token": getattr(job, "active_operation_token", None),
    }


def _restore_reservation(job: JobState, snapshot: dict[str, Any], token: str) -> None:
    """Undo an unexecuted reservation without treating rollback as a lifecycle transition."""
    with job.lock:
        if getattr(job, "active_operation_token", None) != token:
            return
        for name, value in snapshot.items():
            setattr(job, name, value)
        try:
            job._persist()
        except Exception:
            job.status = "failed"
            job.verification_passed = False
            job.error_message = "Operation could not be scheduled and its rollback could not be saved."
            raise


# ── Idempotency Registry ──────────────────────────────────────────────────────

@dataclass
class IdempotencyRecord:
    fingerprint: str
    job_id: str
    status: str  # "reserved" or "committed"
    owner_token: str
    created_at: float


class IdempotencyRegistry:
    """In-memory idempotency key tracker with atomic reservation and TTL expiration (Finding 5)."""

    def __init__(self, ttl_s: float = 86400.0):
        self.ttl_s = ttl_s
        self.records: dict[str, IdempotencyRecord] = {}
        self.lock = threading.Lock()

    def reserve(self, key: str, fingerprint: str) -> tuple[str, str]:
        """
        Atomically reserve an idempotency key before admission or work begins.
        Returns:
            ("REPLAY", job_id) if key was already successfully committed.
            ("NEW", owner_token) if key was newly reserved for the caller.
        Raises:
            IdempotencyConflictError if:
              - key was previously used with a different request fingerprint.
              - another concurrent request for the same key is in progress.
        """
        with self.lock:
            self._evict_expired()
            rec = self.records.get(key)
            if rec is not None:
                if rec.fingerprint != fingerprint:
                    raise IdempotencyConflictError(
                        f"Idempotency key '{key}' was previously used with a different request payload."
                    )
                if rec.status == "reserved":
                    raise IdempotencyConflictError(
                        f"A request with idempotency key '{key}' is currently in progress."
                    )
                return "REPLAY", rec.job_id

            owner_token = uuid.uuid4().hex
            self.records[key] = IdempotencyRecord(
                fingerprint=fingerprint,
                job_id="",
                status="reserved",
                owner_token=owner_token,
                created_at=time.time(),
            )
            return "NEW", owner_token

    def commit(self, key: str, owner_token: str, job_id: str) -> None:
        """Commit a reserved key to the created job_id."""
        with self.lock:
            rec = self.records.get(key)
            if rec and rec.owner_token == owner_token:
                rec.job_id = job_id
                rec.status = "committed"

    def release(self, key: str, owner_token: str) -> None:
        """Release a reserved key on submission failure."""
        with self.lock:
            rec = self.records.get(key)
            if rec and rec.owner_token == owner_token and rec.status == "reserved":
                del self.records[key]

    def check(self, key: str, fingerprint: str) -> str | None:
        """Compatibility check helper."""
        with self.lock:
            self._evict_expired()
            rec = self.records.get(key)
            if not rec:
                return None
            if rec.fingerprint != fingerprint:
                raise IdempotencyConflictError(
                    f"Idempotency key '{key}' was previously used with a different request payload."
                )
            return rec.job_id if rec.status == "committed" else None

    def record(self, key: str, fingerprint: str, job_id: str) -> None:
        """Compatibility record helper."""
        with self.lock:
            self._evict_expired()
            self.records[key] = IdempotencyRecord(
                fingerprint=fingerprint,
                job_id=job_id,
                status="committed",
                owner_token="",
                created_at=time.time(),
            )

    def _evict_expired(self) -> None:
        now = time.time()
        expired = [k for k, r in self.records.items() if now - r.created_at > self.ttl_s]
        for k in expired:
            del self.records[k]


# ── Admission Permit & Capacity Manager ───────────────────────────────────────

class AdmissionPermit:
    """Token representing a granted slot in the admitted job queue."""

    def __init__(self, manager: JobAdmissionManager):
        self.manager = manager
        self._released = False

    def release(self) -> None:
        if not self._released:
            self.manager._release_slot()
            self._released = True

    def __enter__(self) -> AdmissionPermit:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()


class JobAdmissionManager:
    """Controls capacity and execution concurrency for background jobs."""

    def __init__(self, max_workers: int = 2, max_admitted: int = 4):
        self.max_workers = max_workers
        self.max_admitted = max_admitted
        self.semaphore = threading.BoundedSemaphore(max_admitted)
        self.executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="cv-worker")
        self.lock = threading.Lock()
        self._admitted_count = 0

    def try_acquire(self) -> AdmissionPermit | None:
        """Attempt non-blocking acquisition of an admission permit."""
        acquired = self.semaphore.acquire(blocking=False)
        if not acquired:
            return None
        with self.lock:
            self._admitted_count += 1
        return AdmissionPermit(self)

    def _release_slot(self) -> None:
        with self.lock:
            self._admitted_count = max(0, self._admitted_count - 1)
        try:
            self.semaphore.release()
        except ValueError:
            pass

    def shutdown(self, wait: bool = True) -> None:
        self.executor.shutdown(wait=wait)


# ── Job Service ───────────────────────────────────────────────────────────────

class PermitGuard:
    """Thread-safe, idempotent guard to ensure admission permits are released at most once (Findings 4 & 5)."""

    def __init__(self, permit: Any) -> None:
        self.permit = permit
        self.released = False
        self._lock = threading.Lock()

    def release(self) -> None:
        with self._lock:
            if not self.released and self.permit is not None:
                self.released = True
                try:
                    self.permit.release()
                except Exception:
                    pass


class JobLease:
    """Keep storage ownership until a request or worker finishes using its job."""

    def __init__(self, service: JobService, job: JobState | None = None):
        self.service = service
        self.job = job
        self.released = False

    def release(self) -> None:
        with self.service._lease_condition:
            if self.released:
                return
            self.released = True
            if self.job is not None:
                with self.job.lock:
                    self.job._pins -= 1
            self.service._lease_count -= 1
            self.service._lease_condition.notify_all()


class JobService:
    """
    Central orchestration service managing transactional job admission,
    staging, lifecycle, idempotency, and reformatting.
    """

    def __init__(self, jobs_dir: Path, cfg: config.EngineConfig | None = None):
        self.jobs_dir = Path(jobs_dir)
        self.config = cfg or config.EngineConfig.from_env()
        self.limits: IngestionLimits = self.config.limits
        self.storage_lock = StorageDirectoryLock(self.jobs_dir)
        self.admission = JobAdmissionManager(
            max_workers=self.config.max_workers,
            max_admitted=self.config.max_admitted_jobs,
        )
        self.idempotency = IdempotencyRegistry(ttl_s=self.config.idempotency_ttl_s)
        self.jobs: dict[str, JobState] = {}
        self.jobs_lock = threading.RLock()
        self._lease_condition = threading.Condition(self.jobs_lock)
        self._lease_count = 0
        self._started = False
        self.browser_token = uuid.uuid4().hex
        self._stopping = False
        self._shutdown_lock = threading.Lock()
        self._cleanup_stop = threading.Event()
        self._cleanup_thread = None
        self._deletion_lock = threading.RLock()

    def start(self, restore: bool = True) -> None:
        """Initialize service and acquire storage lock."""
        with self.jobs_lock:
            if self._stopping:
                raise InvalidJobStateError("This service has stopped; create a new service to restart it.")
            if self._started:
                return
            self.storage_lock.acquire()
            if restore:
                self._restore_existing_jobs()
            self._started = True
        self._cleanup_stop.clear()
        self._cleanup_thread = threading.Thread(target=self._cleanup_loop, name="cv-retention", daemon=True)
        self._cleanup_thread.start()

    def begin_dashboard_shutdown(self) -> None:
        """Refuse shutdown until all admitted work and current readers finish."""
        with self.jobs_lock, self.admission.lock:
            if self._lease_count or self.admission._admitted_count or any(
                self._job_is_owned(job) for job in self.jobs.values()
            ):
                raise InvalidJobStateError("Work is active. Wait for it to finish before stopping the engine.")
            self._stopping = True

    def stop(self, wait: bool = True) -> None:
        """Shutdown service, workers, and release storage lock."""
        if not wait:
            raise ValueError("Storage ownership requires a complete shutdown; use wait=True.")
        with self._shutdown_lock:
            with self.jobs_lock:
                self._stopping = True
            self._cleanup_stop.set()
            if self._cleanup_thread:
                self._cleanup_thread.join()
            self.admission.shutdown(wait=True)
            with self._lease_condition:
                self._lease_condition.wait_for(lambda: self._lease_count == 0)
                self.storage_lock.release()
                self._started = False

    @contextmanager
    def _service_access(self):
        with self.jobs_lock:
            if self._stopping:
                raise InvalidJobStateError("The service is shutting down.")
            self._lease_count += 1
            lease = JobLease(self)
        try:
            yield
        finally:
            lease.release()

    def _pin_job(self, job: JobState) -> JobLease:
        with self.jobs_lock:
            if self._stopping:
                raise InvalidJobStateError("The service is shutting down.")
            cached = self.jobs.get(job.job_id)
            if cached is None and job._service_owner is None and not job._retired and job.job_dir.resolve().parent == self.jobs_dir.resolve():
                if job.job_dir.name != job.job_id:
                    raise InvalidJobStateError("Job identity does not match its owned storage directory.")
                self._cache_job_locked(job)
                cached = job
            with job.lock:
                if job._retired or (cached is not job and (cached is not None or job._service_owner is not None)):
                    raise InvalidJobStateError("This job state was detached; reload the job before changing it.")
                if cached is job:
                    if job._service_owner not in (None, self.storage_lock.owner_id):
                        raise InvalidJobStateError("This job belongs to another service.")
                    job._service_owner = self.storage_lock.owner_id
                job._pins += 1
                self._lease_count += 1
                return JobLease(self, job)

    @contextmanager
    def job_mutation(self, job: JobState):
        lease = self._pin_job(job)
        try:
            yield job
        finally:
            lease.release()

    def job_context(self, job: JobState) -> dict[str, Any]:
        """Expose request routing identity without server endpoints or credentials."""
        with job.lock:
            return {
                "provider": job.options.get("provider") or self.config.llm_provider,
                "base_url": self._public_job_endpoint(job),
                "model": job.options.get("model", ""),
                "requires_api_key": job.requires_api_key,
            }

    def _public_job_endpoint(self, job: JobState) -> str:
        endpoint = job.options.get("base_url", "")
        if not endpoint:
            return ""
        if not isinstance(endpoint, str) or any(char.isspace() or char in "<>" for char in endpoint):
            return "[REDACTED ENDPOINT]"
        secrets = job._secrets + tuple(key for key in (
            self.config.openai_api_key, self.config.custom_api_key,
            self.config.gemini_api_key, self.config.anthropic_api_key,
        ) if key)
        try:
            parsed = urlsplit(endpoint)
            if parsed.scheme not in {"http", "https"} or not parsed.hostname:
                return "[REDACTED ENDPOINT]"
            parsed.port
            return sanitize_diagnostic_message(parsed.geturl(), secrets=secrets)
        except ValueError:
            return "[REDACTED ENDPOINT]"

    @staticmethod
    def _job_is_owned(job: JobState) -> bool:
        from .state import ACTIVE_STATUSES
        return bool(job.status in ACTIVE_STATUSES or getattr(job, "active_operation_token", None)
                    or job._pins or getattr(job, "_readers", 0))

    def _restore_existing_jobs(self) -> None:
        """Scan jobs_dir and load valid state snapshots."""
        if not self.jobs_dir.is_dir():
            return
        for state_file in self.jobs_dir.glob("*/job_state.json"):
            job = load_or_quarantine_state(state_file)
            if job:
                self._cache_job_locked(job)

    def _cache_job_locked(self, job: JobState) -> None:
        previous = self.jobs.get(job.job_id)
        if previous is not None and previous is not job:
            if self._job_is_owned(previous):
                raise InvalidJobStateError("An active job already owns this storage directory.")
            previous.retire()
        if job.job_id not in self.jobs and len(self.jobs) >= self.config.max_loaded_jobs:
            inactive = [entry for entry in self.jobs.values() if not self._job_is_owned(entry)]
            if not inactive:
                raise QueueCapacityExceededError("In-memory job capacity is occupied by active work.")
            evicted = min(inactive, key=lambda entry: entry.updated_at)
            evicted.retire()
            del self.jobs[evicted.job_id]
        job._service_owner = self.storage_lock.owner_id
        self.jobs[job.job_id] = job

    def get_job(self, job_id: str) -> JobState | None:
        import re
        if not isinstance(job_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", job_id):
            return None
        with self.jobs_lock:
            cached = self.jobs.get(job_id)
            if cached:
                return cached
            path = self.jobs_dir / job_id / "job_state.json"
            if path.parent.is_symlink() or path.parent.resolve().parent != self.jobs_dir.resolve():
                return None
            job = load_or_quarantine_state(path)
            if job:
                self._cache_job_locked(job)
            return job

    @contextmanager
    def job_access(self, job_id: str):
        with self.jobs_lock:
            job = self.get_job(job_id)
            if job is None:
                raise JobNotFoundError("Job not found")
            lease = self._pin_job(job)
        try:
            yield job
        finally:
            lease.release()

    def delete_job(self, job_id: str) -> None:
        with self._service_access(), self._deletion_lock:
            self._delete_job_owned(job_id)

    def _delete_job_owned(self, job_id: str, cutoff: float | None = None) -> bool:
        with self.jobs_lock:
            job = self.get_job(job_id)
            if job is None:
                raise JobNotFoundError("Job not found")
            with job.lock:
                if self._job_is_owned(job):
                    raise InvalidJobStateError("This job is being processed or read. Retry deletion when it is inactive.")
                if cutoff is not None and job.updated_at >= cutoff:
                    return False
                root = self.jobs_dir.resolve()
                target = job.job_dir.resolve()
                expected = (root / job.job_id).resolve()
                if target == root or target != expected or target.parent != root or job.job_dir.is_symlink():
                    raise ValueError("Refusing deletion outside the owned job directory.")
                tombstone = root / (".deleting_" + job.job_id + "_" + uuid.uuid4().hex)
                job.job_dir.replace(tombstone)
                job.status = "deleted"
                job.retire()
                del self.jobs[job.job_id]
        self._remove_tombstone(tombstone)
        return True

    def _remove_tombstone(self, target: Path) -> None:
        with self._deletion_lock:
            root = self.jobs_dir.resolve()
            resolved = target.resolve()
            if target.is_symlink() or resolved.parent != root or not target.name.startswith(".deleting_"):
                raise ValueError("Refusing cleanup outside an owned deletion directory.")
            if resolved.exists():
                shutil.rmtree(resolved)

    def cleanup_expired(self, now: float | None = None) -> dict:
        with self._service_access():
            return self._cleanup_expired(now)

    def _cleanup_expired(self, now: float | None = None) -> dict:
        cutoff = (now if now is not None else time.time()) - self.config.retention_days * 86400
        outcome = {"deleted": 0, "failed": 0}
        for state_file in self.jobs_dir.glob("*/job_state.json"):
            if not self.config.retention_days:
                break
            if state_file.parent.name.startswith("."):
                continue
            try:
                with self._deletion_lock:
                    if self._delete_job_owned(state_file.parent.name, cutoff):
                        outcome["deleted"] += 1
            except (InvalidJobStateError, JobNotFoundError, QueueCapacityExceededError):
                continue
            except (OSError, ValueError):
                outcome["failed"] += 1
        for tombstone in self.jobs_dir.glob(".deleting_*"):
            try:
                self._remove_tombstone(tombstone)
            except (OSError, ValueError):
                outcome["failed"] += 1
        return outcome

    def _cleanup_loop(self) -> None:
        from .diagnostics import log_message
        while not self._cleanup_stop.wait(self.config.cleanup_interval_s):
            try:
                outcome = self.cleanup_expired()
            except (InvalidJobStateError, JobNotFoundError, QueueCapacityExceededError, OSError):
                if self._stopping:
                    return
                log_message("Retention could not complete this sweep; it will retry.", component="storage", code="RETENTION_FAILED")
                continue
            if outcome["failed"]:
                log_message("Some inactive job files could not be removed; check storage permissions.", component="storage", code="RETENTION_FAILED")

    def compute_request_fingerprint(
        self,
        files: list[UploadedFile],
        fields: dict[str, str],
    ) -> str:
        """Compute content hash of incoming submission inputs, excluding secrets."""
        h = hashlib.sha256()
        # Non-secret options
        for key in sorted(fields.keys()):
            if key not in ("api_key",):
                h.update(f"{key}={fields[key]}\n".encode("utf-8"))
        # Uploaded files
        for f in sorted(files, key=lambda x: (x.field_name, x.safe_name)):
            h.update(f.field_name.encode("utf-8"))
            h.update(f.safe_name.encode("utf-8"))
            h.update(f.content)
        return h.hexdigest()

    def submit_job(
        self,
        parsed: ParsedMultipart,
        options: dict[str, Any],
        submitted_key: str = "",
        idempotency_key: str | None = None,
    ) -> tuple[JobState, bool]:
        with self._service_access():
            return self._submit_job(parsed, options, submitted_key, idempotency_key)

    def _submit_job(
        self,
        parsed: ParsedMultipart,
        options: dict[str, Any],
        submitted_key: str = "",
        idempotency_key: str | None = None,
    ) -> tuple[JobState, bool]:
        """
        Transactionally validate, stage, and admit a new job (Findings 4 & 5).
        Returns: (job, is_replayed)
        """
        all_files: list[UploadedFile] = []
        for flist in parsed.files.values():
            all_files.extend(flist)

        fingerprint = self.compute_request_fingerprint(all_files, parsed.fields)
        owner_token: str | None = None

        # 1. Atomic idempotency reservation (Finding 5)
        if idempotency_key:
            action, res_val = self.idempotency.reserve(idempotency_key, fingerprint)
            if action == "REPLAY":
                job_id = res_val
                with self.jobs_lock:
                    existing_job = self.get_job(job_id)
                if existing_job:
                    return existing_job, True
                raise JobNotFoundError(f"Replayed job {job_id} not found in state store")
            owner_token = res_val

        staging_dir: Path | None = None
        permit: AdmissionPermit | None = None
        job_dir: Path | None = None
        job: JobState | None = None
        registered_job_id: str | None = None
        worker_lease: JobLease | None = None
        guard: PermitGuard | None = None
        scheduled = False

        try:
            # 2. Content validation before staging
            for up_file in all_files:
                if len(up_file.content) == 0:
                    raise ValueError(f"Empty file: {up_file.safe_name}")

                ext = os.path.splitext(up_file.safe_name)[1].lower()
                if ext == ".doc":
                    raise ValueError(f"Legacy .doc format is not supported for {up_file.safe_name}. Please convert to .docx or .pdf.")
                if ext == ".pdf":
                    validate_pdf_limits(up_file.content, self.limits)
                elif ext == ".docx":
                    validate_docx_archive(up_file.content, self.limits)
                elif ext in (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"):
                    validate_image_decode(up_file.content, self.limits)

            # 3. Transactional staging directory
            request_id = uuid.uuid4().hex
            staging_dir = self.jobs_dir / f".staging_{request_id}"
            staging_dir.mkdir(parents=True, exist_ok=True)
            staging_certs = staging_dir / "certificates"
            staging_certs.mkdir(exist_ok=True)

            cert_counter = 0
            has_cv = False
            has_jd = False

            for up_file in all_files:
                if up_file.field_name == "cv_file":
                    ext = os.path.splitext(up_file.safe_name)[1]
                    (staging_dir / f"old_cv{ext}").write_bytes(up_file.content)
                    has_cv = True
                elif up_file.field_name == "jd_file":
                    ext = os.path.splitext(up_file.safe_name)[1]
                    (staging_dir / f"job_description{ext}").write_bytes(up_file.content)
                    has_jd = True
                elif up_file.field_name == "certs":
                    cert_counter += 1
                    safe_name = safe_cert_filename(up_file.safe_name, cert_counter)
                    (staging_certs / safe_name).write_bytes(up_file.content)

            if not has_cv:
                raise ValueError("A CV file is required")

            if not has_jd and "jd_text" in parsed.fields:
                jd_text = parsed.fields["jd_text"].strip()
                if jd_text:
                    (staging_dir / "job_description.txt").write_text(jd_text, encoding="utf-8")

            if "new_exp" in parsed.fields:
                new_exp = parsed.fields["new_exp"].strip()
                if new_exp:
                    (staging_dir / "new_experiences.txt").write_text(new_exp, encoding="utf-8")

            # 4. Acquire admission permit (Check Capacity)
            permit = self.admission.try_acquire()
            if permit is None:
                raise QueueCapacityExceededError(
                    "The job queue is full. Try again after an active job completes."
                )
            guard = PermitGuard(permit)

            # 5. Move staging to permanent job directory
            job_id = str(uuid.uuid4())
            job_dir = self.jobs_dir / job_id
            staging_dir.replace(job_dir)
            staging_dir = None

            # 6. Initialize JobState and register
            job = JobState(job_id, job_dir)
            job.options = {"provider": self.config.llm_provider, **options}
            job.requires_api_key = bool(submitted_key)
            operation_token = uuid.uuid4().hex
            job.active_operation_token = operation_token
            job.set_status("queued")

            with self.jobs_lock:
                self._cache_job_locked(job)
            registered_job_id = job_id
            worker_lease = self._pin_job(job)

            # 7. Submit to background worker pool
            def _worker():
                try:
                    with job.lock:
                        if getattr(job, "active_operation_token", None) != operation_token:
                            return
                        job.set_status("running")
                    run_pipeline(job, job.options, submitted_key=submitted_key)
                except Exception as exc:
                    with job.lock:
                        job.error_message = format_safe_error(exc)
                        job.set_status("failed")
                finally:
                    with job.lock:
                        if getattr(job, "active_operation_token", None) == operation_token:
                            job.active_operation_token = None
                    worker_lease.release()
                    guard.release()

            self.admission.executor.submit(_worker)
            scheduled = True

            if idempotency_key and owner_token:
                self.idempotency.commit(idempotency_key, owner_token, job_id)
                owner_token = None

            return job, False

        except Exception:
            if scheduled:
                raise
            # Transaction Rollback (Finding 4)
            if guard is not None:
                guard.release()
            if worker_lease is not None:
                worker_lease.release()

            if registered_job_id:
                with self.jobs_lock:
                    self.jobs.pop(registered_job_id, None)
                    job.retire()

            if idempotency_key and owner_token:
                try:
                    self.idempotency.release(idempotency_key, owner_token)
                except Exception:
                    pass

            if staging_dir and staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)

            if job_dir and job_dir.exists():
                shutil.rmtree(job_dir, ignore_errors=True)

            raise

    def resume_questionnaire(
        self,
        job_id: str,
        answers_dict: dict[str, str],
        submitted_key: str = "",
    ) -> None:
        with self.job_access(job_id) as job:
            self._resume_questionnaire(job, answers_dict, submitted_key)

    def _resume_questionnaire(
        self, job: JobState, answers_dict: dict[str, str], submitted_key: str,
    ) -> None:
        """Reserve capacity and roll back all mutations if resume cannot be scheduled."""
        with job.lock:
            if job.status not in ("needs_info", "awaiting_input") or getattr(job, "active_operation_token", None):
                raise InvalidJobStateError("Questionnaire answers can only resume a job waiting for information")
        permit = self.admission.try_acquire()
        if permit is None:
            raise QueueCapacityExceededError("The job queue is full. Try again after an active job completes.")
        guard = PermitGuard(permit)
        token = uuid.uuid4().hex
        snapshot: dict[str, Any] | None = None
        prior_bytes: bytes | None = None
        worker_lease: JobLease | None = None
        answers_path = job.job_dir / "questionnaire_answers.txt"
        try:
            worker_lease = self._pin_job(job)
            with job.lock:
                if job.status not in ("needs_info", "awaiting_input") or getattr(job, "active_operation_token", None):
                    raise InvalidJobStateError("Questionnaire answers can only resume a job waiting for information")
                prior_bytes = answers_path.read_bytes() if answers_path.exists() else None
                from .intake import parse_questionnaire_fields
                previous = parse_questionnaire_fields(answers_path)
                previous.update(answers_dict)
                snapshot = _reservation_snapshot(job)
                job.active_operation_token = token
                answers_path.write_text(json.dumps(previous, indent=2), encoding="utf-8")
                job.log("  [OK] Questionnaire answers received. Resuming pipeline...")
                job.set_status("queued")

            def worker():
                try:
                    with job.lock:
                        if getattr(job, "active_operation_token", None) != token:
                            return
                        job.set_status("running")
                    run_pipeline(job, job.options, submitted_key=submitted_key)
                except Exception as exc:
                    with job.lock:
                        job.error_message = format_safe_error(exc)
                        job.set_status("failed")
                finally:
                    with job.lock:
                        if getattr(job, "active_operation_token", None) == token:
                            job.active_operation_token = None
                    worker_lease.release()
                    guard.release()

            self.admission.executor.submit(worker)
        except Exception:
            guard.release()
            try:
                if snapshot is not None:
                    with job.lock:
                        if getattr(job, "active_operation_token", None) == token:
                            if prior_bytes is None:
                                answers_path.unlink(missing_ok=True)
                            else:
                                answers_path.write_bytes(prior_bytes)
                            _restore_reservation(job, snapshot, token)
            finally:
                if worker_lease is not None:
                    worker_lease.release()
            raise

    def review_job(self, job: JobState, markdown: str, request: dict) -> tuple[dict[str, Any], int]:
        try:
            with self.job_mutation(job):
                return self._review_job(job, markdown, request)
        except InvalidJobStateError as exc:
            return {"error": str(exc), "code": "JOB_STALE"}, 409
        except QueueCapacityExceededError as exc:
            return {"error": str(exc), "code": "QUEUE_FULL"}, 503

    def _review_job(self, job: JobState, markdown: str, request: dict) -> tuple[dict[str, Any], int]:
        try:
            change = ReviewChange.from_dict(request)
            with job.lock:
                validate_review_target(job, _load_job_source_records(job.job_dir), change)
        except (TypeError, ValueError) as exc:
            return {"error": str(exc), "code": "INVALID_REVIEW"}, 400
        return self.reformat_job(job, markdown, change)

    def reformat_job(self, job: JobState, markdown: str, review_change: ReviewChange | None = None) -> tuple[dict[str, Any], int]:
        try:
            with self.job_mutation(job):
                return self._schedule_reformat(job, markdown, review_change)
        except InvalidJobStateError as exc:
            return {"error": str(exc), "code": "JOB_STALE"}, 409
        except QueueCapacityExceededError as exc:
            return {"error": str(exc), "code": "QUEUE_FULL"}, 503

    def reformat_draft(self, job: JobState, markdown: str, version: DraftVersion) -> tuple[dict[str, Any], int]:
        try:
            with self.job_mutation(job):
                return self._schedule_reformat(job, markdown, None, version)
        except InvalidJobStateError as exc:
            return {"error": str(exc), "code": "JOB_STALE"}, 409
        except QueueCapacityExceededError as exc:
            return {"error": str(exc), "code": "QUEUE_FULL"}, 503

    def _schedule_reformat(self, job: JobState, markdown: str, review_change: ReviewChange | None,
                           version: DraftVersion | None = None) -> tuple[dict[str, Any], int]:
        """
        Synchronously reformat an edited draft bounded by worker capacity, timeout,
        and strict operation ownership (Findings 4, 5, 6).
        """
        if len(markdown) > self.config.max_context_chars:
            return {"error": "Edited draft exceeds the configured character budget.", "code": "DRAFT_TOO_LARGE"}, 413
        with job.lock:
            if version and not version.matches(job):
                return {"error": "Sources or draft changed. Your unsaved text is preserved; load the latest saved draft before retrying.",
                        "code": "REVISION_CONFLICT"}, 409
            if job.status not in {"completed", "partial_success", "blocked_hallucination", "blocked_structure", "failed", "created"} or getattr(job, "active_operation_token", None):
                return {"error": "This job is busy or waiting for information", "code": "JOB_BUSY"}, 409
            if review_change and (review_change.expected_revision != job.artifact_revision or review_change.expected_source_revision != job.source_revision):
                return {"error": "Sources or draft changed; reload the factual review.", "code": "REVISION_CONFLICT"}, 409

        permit = self.admission.try_acquire()
        if permit is None:
            return {"error": "The job queue is full. Try again shortly.", "code": "QUEUE_FULL"}, 503
        permit_guard = PermitGuard(permit)

        # Generate operation ownership token (Finding 5)
        operation_token = uuid.uuid4().hex
        worker_lease: JobLease | None = None
        try:
            worker_lease = self._pin_job(job)
            reservation_error = None
            with job.lock:
                if version and not version.matches(job):
                    reservation_error = {"error": "Sources or draft changed. Your unsaved text is preserved; load the latest saved draft before retrying.",
                                         "code": "REVISION_CONFLICT"}
                elif job.status not in {"completed", "partial_success", "blocked_hallucination", "blocked_structure", "failed", "created"} or getattr(job, "active_operation_token", None):
                    reservation_error = {"error": "This job is busy or waiting for information", "code": "JOB_BUSY"}
                elif review_change and (review_change.expected_revision != job.artifact_revision or review_change.expected_source_revision != job.source_revision):
                    reservation_error = {"error": "Sources or draft changed; reload the factual review.", "code": "REVISION_CONFLICT"}
                else:
                    prior_state = _reservation_snapshot(job)
                    job.active_operation_token = operation_token
                    job.verification_passed = False
                    job.set_status("reformatting")
            if reservation_error is not None:
                worker_lease.release()
                permit_guard.release()
                return reservation_error, 409
        except Exception as exc:
            permit_guard.release()
            if worker_lease is not None:
                worker_lease.release()
            with job.lock:
                job.verification_passed = False
                job.status = "failed"
                job.active_operation_token = None
            return {
                "error": "Reformat could not reserve its state: " + format_safe_error(exc, secrets=job._secrets),
                "verification_passed": False,
            }, 500

        def _reformat_worker() -> tuple[dict[str, Any], int]:
            try:
                # Check ownership before starting
                with job.lock:
                    if getattr(job, "active_operation_token", None) != operation_token:
                        # Operation was cancelled or superseded while queued
                        return {"error": "Operation superseded", "code": "SUPERSEDED"}, 409
                from dataclasses import replace
                layout_cfg = replace(self.config)
                config.apply_output_options(layout_cfg, job.options)
                cfg_token = config.set_config(layout_cfg)
                try:
                    if review_change is None:
                        result = self._execute_reformat(job, markdown, operation_token=operation_token)
                    else:
                        result = self._execute_reformat(job, markdown, operation_token=operation_token, review_change=review_change)
                finally:
                    config.reset_config(cfg_token)
                return result
            finally:
                with job.lock:
                    if getattr(job, "active_operation_token", None) == operation_token:
                        job.active_operation_token = None
                worker_lease.release()
                permit_guard.release()

        try:
            future = self.admission.executor.submit(_reformat_worker)
        except Exception:
            # Finding 4: Scheduling failed before worker could start; roll back state and permit
            permit_guard.release()
            try:
                _restore_reservation(job, prior_state, operation_token)
            except Exception:
                pass
            finally:
                worker_lease.release()
            return {"error": "Reformat could not be scheduled. Retry when capacity is available.", "code": "INTERNAL_ERROR", "verification_passed": False}, 500

        try:
            return future.result(timeout=60.0)
        except TimeoutError:
            # Finding 5: Controlled timeout handling for queued vs running work
            cancelled = future.cancel()
            if cancelled:
                # Queued work was successfully cancelled before executing!
                permit_guard.release()
                try:
                    _restore_reservation(job, prior_state, operation_token)
                except Exception:
                    return {"error": job.error_message, "code": "ROLLBACK_FAILED", "verification_passed": False}, 500
                finally:
                    worker_lease.release()
                return {
                    "error": "Reformat operation timed out while queued and was safely cancelled.",
                    "code": "QUEUE_TIMEOUT",
                    "verification_passed": False,
                }, 504
            else:
                # Work is ALREADY RUNNING on a worker thread!
                # Do NOT double-release permit; running worker will release when done.
                # Keep status as 'reformatting' so no concurrent retry can overlap.
                return {
                    "error": "Reformat operation exceeded client timeout while executing.",
                    "code": "EXECUTION_TIMEOUT",
                    "verification_passed": False,
                }, 504
        except Exception as exc:
            with job.lock:
                job.verification_passed = False
                job.error_message = "Reformat execution failed: " + format_safe_error(exc, secrets=job._secrets)
                try:
                    job.set_status("failed")
                except Exception:
                    job.status = "failed"
            return {"error": job.error_message, "code": "INTERNAL_ERROR", "verification_passed": False}, 500

    def _execute_reformat(self, job: JobState, markdown: str, operation_token: str | None = None, review_change: ReviewChange | None = None) -> tuple[dict[str, Any], int]:
        try:
            # Finding 5: Validate operation ownership before mutating or writing files
            if operation_token is not None:
                with job.lock:
                    if getattr(job, "active_operation_token", None) != operation_token:
                        return {"error": "Operation superseded", "code": "SUPERSEDED"}, 409

            output_dir = job.job_dir / "output"
            output_dir.mkdir(parents=True, exist_ok=True)
            _remove_cv_deliverables(output_dir)

            source_records = _load_job_source_records(job.job_dir)
            if review_change:
                source_records = record_review(job, _load_original_source_records(job.job_dir), review_change, markdown)
            job.review_history = read_review_history(job.job_dir)
            job.source_records = [record.to_dict() for record in source_records]
            candidate_records = [r for r in source_records if is_candidate_evidence(r)]
            draft_rev = compute_draft_revision(markdown)
            source_rev = compute_source_revision(candidate_records) if candidate_records else ""
            job.draft_revision = draft_rev
            job.source_revision = source_rev
            job.research = {}
            jd_path = job.job_dir / "target_job_description.txt"
            jd_text = jd_path.read_text(encoding="utf-8") if jd_path.exists() else ""
            keywords = extract_jd_keywords(jd_text)
            job.ats_before = score_cv_against_jd("\n\n".join(record.text for record in candidate_records), keywords).match_score_pct
            update_draft_coverage(job, markdown, keywords)

            target_role = ""
            exclusions: list[str] = []
            if "exclusions" in job.options and job.options["exclusions"]:
                opt_excl = job.options["exclusions"]
                if isinstance(opt_excl, list):
                    exclusions.extend(opt_excl)
                elif isinstance(opt_excl, str):
                    exclusions.append(opt_excl)

            answers_file = job.job_dir / "questionnaire_answers.txt"
            if answers_file.exists():
                try:
                    structured_ans = json.loads(answers_file.read_text(encoding="utf-8"))
                    for f_name, f_val in structured_ans.items():
                        if f_val and str(f_val).strip():
                            if is_preference_field(f_name) and any(w in f_name.lower() for w in ("not want", "avoid", "exclusion")):
                                exclusions.append(str(f_val).strip())
                            elif is_preference_field(f_name) and "target" in f_name.lower():
                                target_role = str(f_val).strip()
                except Exception:
                    pass

            if not exclusions and source_records:
                for r in source_records:
                    if getattr(r, "source_role", "") == SourceRole.PREFERENCE.value:
                        sh = getattr(getattr(r, "coordinates", None), "section_heading", "")
                        if any(w in sh.lower() for w in ("not want", "avoid", "exclusion")):
                            exclusions.append(r.text.strip())

            active_profile = getattr(job, "profile_type", "") or job.options.get("profile_type", "experienced")
            val = validate_output_structure(
                markdown,
                profile_type=active_profile,
                candidate_records=candidate_records,
                exclusions=exclusions,
            )

            job.artifact_revision += 1

            if not val.valid:
                job.cv_markdown = markdown
                job.draft_revision = draft_rev
                job.source_revision = source_rev
                job.verification_passed = False
                job.coverage_ok = False
                job.claims = []
                job.gap_analysis = ""
                job.roadmap_status = "blocked"

                preserved_warnings = [
                    w for w in job.warnings
                    if not w.startswith("Fatal structural issue:")
                    and not w.startswith("Exclusion violation:")
                    and not w.startswith("Structural warning:")
                ]
                new_warnings = [f"Fatal structural issue: {iss}" for iss in val.blocking_issues]
                new_warnings.extend([f"Exclusion violation: {iss}" for iss in val.exclusion_issues])
                if getattr(val, "advisory_warnings", None):
                    new_warnings.extend([f"Structural warning: {iss}" for iss in val.advisory_warnings])
                job.warnings = preserved_warnings + new_warnings

                rejection_reasons = val.blocking_issues + val.exclusion_issues
                err_msg = f"Structural validation failed: {', '.join(rejection_reasons)}"
                job.error_message = err_msg

                # Publish unverified revision atomically
                published = publish_revision(
                    output_dir=output_dir,
                    job_id=job.job_id,
                    artifact_revision=job.artifact_revision,
                    state_revision=job.state_revision,
                    source_revision=source_rev,
                    draft_revision=draft_rev,
                    verification_passed=False,
                    structural_valid=False,
                    blocking_issues=val.blocking_issues,
                    exclusion_issues=val.exclusion_issues,
                    files_to_publish={"draft_cv.md": markdown, **job_audit_files(job)},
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
                return {
                    "status": "blocked_structure",
                    "verification_passed": False,
                    "docx_created": False,
                    "pdf_created": False,
                    "error": err_msg,
                    "blocking_issues": rejection_reasons,
                    "structural_issues": val.blocking_issues,
                    "exclusion_issues": val.exclusion_issues,
                    "artifact_revision": job.artifact_revision,
                }, 409

            # Clean superseded structural and exclusion warnings
            job.warnings = [
                w for w in job.warnings
                if not w.startswith("Fatal structural issue:")
                and not w.startswith("Exclusion violation:")
                and not w.startswith("Structural warning:")
            ]
            if getattr(val, "advisory_warnings", None):
                job.warnings.extend([f"Structural warning: {iss}" for iss in val.advisory_warnings])

            # Fact-check verification gate
            verification = verify_cv(
                markdown,
                candidate_records if candidate_records else _load_job_source_text(job.job_dir),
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
            job.cv_markdown = markdown
            job.draft_revision = draft_rev
            job.source_revision = source_rev
            job.gap_analysis = ""
            job.roadmap_status = "stale"
            job.roadmap_error = "Regenerate the roadmap for this revised CV."

            vr_md = generate_verification_report_md(verification)

            if not verification.passed:
                job.error_message = "Edited CV requires factual review before delivery."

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
                        "draft_cv.md": markdown,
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
                job.set_status("blocked_hallucination")
                return {
                    "status": job.status,
                    "verification_passed": False,
                    "docx_created": False,
                    "pdf_created": False,
                    "error": job.error_message,
                    "artifact_revision": job.artifact_revision,
                }, 409

            # Verified: format deliverables
            formatted = format_verified_cv(markdown, output_dir, job.options.get("generate_pdf", True))
            job.warnings.extend(formatted.get("layout_warnings", []))
            job.error_message = ""

            files_to_publish: dict[str, bytes | str | Path] = {
                **job_audit_files(job),
                "cv_tailored.md": markdown,
                "draft_cv.md": markdown,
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

            published = publish_revision(
                output_dir=output_dir,
                job_id=job.job_id,
                artifact_revision=job.artifact_revision,
                state_revision=job.state_revision,
                source_revision=source_rev,
                draft_revision=draft_rev,
                verification_passed=True,
                structural_valid=True,
                blocking_issues=[],
                exclusion_issues=[],
                files_to_publish=files_to_publish,
                pdf_outcome=formatted,
                claims=job.claims,
                ats_before=job.ats_before,
                ats_after=job.ats_after,
                matched_keywords=job.matched_keywords,
                missing_keywords=job.missing_keywords,
                warnings=job.warnings,
                audit_context=job_audit_context(job),
            )

            job.artifact_revision = published.artifact_revision
            job.set_status("completed")
            formatted.update(
                verification_passed=True,
                status="reformatted" if formatted.get("pdf_created") else "reformatted_docx_only",
                artifact_revision=job.artifact_revision,
            )
            return formatted, 200

        except ProvenanceIntegrityError as exc:
            job.verification_passed = False
            safe_msg = format_safe_error(exc, secrets=job._secrets)
            msg = f"Reformat rejected: authoritative source_records.json failed integrity check ({safe_msg}). No deliverables released."
            for s in job._secrets:
                if s:
                    msg = msg.replace(s, "[REDACTED]")
            job.error_message = msg
            try:
                job.set_status("failed")
            except Exception:
                job.status = "failed"
            return {"error": job.error_message, "verification_passed": False, "status": "failed"}, 400

        except Exception as exc:
            job.verification_passed = False
            safe_exc = format_safe_error(exc)
            msg = f"Reformat failed ({type(exc).__name__}): {safe_exc}; no deliverables are released."
            job.error_message = msg
            try:
                job.set_status("failed")
            except Exception:
                job.status = "failed"
            return {"error": job.error_message, "verification_passed": False, "status": "failed"}, 500

    def retry_roadmap(self, job: JobState, expected_revision: int, submitted_key: str = "") -> None:
        with self.job_mutation(job):
            self._schedule_roadmap_retry(job, expected_revision, submitted_key)

    def _schedule_roadmap_retry(self, job: JobState, expected_revision: int, submitted_key: str) -> None:
        cfg = _job_config(job.options, submitted_key)
        config.validate_config(cfg)
        guard = None
        worker_lease = None
        snapshot = None
        token = uuid.uuid4().hex
        try:
            worker_lease = self._pin_job(job)
            with job.lock:
                if job.status not in {"completed", "partial_success"} or not job.verification_passed or getattr(job, "active_operation_token", None):
                    raise InvalidJobStateError("Roadmap retry needs an inactive verified CV.")
                if job.artifact_revision != expected_revision:
                    raise InvalidJobStateError("CV revision changed; reload before retrying the roadmap.")
                if job.requires_api_key and not submitted_key.strip():
                    raise ValueError("Enter the original request API key again.")
                permit = self.admission.try_acquire()
                if permit is None:
                    raise QueueCapacityExceededError("The job queue is full. Retry shortly.")
                guard = PermitGuard(permit)
                snapshot = _reservation_snapshot(job)
                snapshot.update(roadmap_status=job.roadmap_status, roadmap_error=job.roadmap_error)
                job.active_operation_token = token
                job.roadmap_status = "generating"
                job.set_status("generating_roadmap")

            def worker():
                cfg_token = None
                budget_token = None
                try:
                    with job.lock:
                        if getattr(job, "active_operation_token", None) != token:
                            return
                        job._secrets = tuple(key for key in (submitted_key, cfg.get_provider_key()) if key)
                    cfg_token = config.set_config(cfg)
                    budget_token = set_job_budget(JobBudget(job_id=job.job_id, overall_timeout=cfg.overall_timeout, max_retries=cfg.max_retries))
                    with job_diagnostics(job):
                        records = _load_job_source_records(job.job_dir)
                        if compute_source_revision(records) != job.source_revision:
                            raise ProvenanceIntegrityError("Candidate source evidence changed; reverify the CV first.")
                        verification = verify_cv(job.cv_markdown, records, strict=True)
                        enforce_review_holds(verification, read_review_history(job.job_dir), records)
                        if not verification.passed:
                            raise ProvenanceIntegrityError("The current CV requires factual review.")
                        jd_path = job.job_dir / "target_job_description.txt"
                        jd_text = jd_path.read_text(encoding="utf-8")
                        report = score_cv_against_jd(job.cv_markdown, extract_jd_keywords(jd_text))
                        generate_job_roadmap(job, jd_text, report, cfg)
                except Exception as exc:
                    with job.lock:
                        job.verification_passed = False
                        job.error_message = format_safe_error(exc, secrets=job._secrets)
                        job.set_status("failed")
                finally:
                    if budget_token is not None:
                        reset_job_budget(budget_token)
                    if cfg_token is not None:
                        config.reset_config(cfg_token)
                    with job.lock:
                        job._secrets = ()
                        if getattr(job, "active_operation_token", None) == token:
                            job.active_operation_token = None
                    worker_lease.release()
                    guard.release()

            self.admission.executor.submit(worker)
        except Exception:
            if guard is not None:
                guard.release()
            try:
                if snapshot is not None:
                    _restore_reservation(job, snapshot, token)
            finally:
                if worker_lease is not None:
                    worker_lease.release()
            raise
