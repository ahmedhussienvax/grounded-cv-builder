"""
cv_engine/server.py
───────────────────
Modernized, zero-dependency Web Server for CV Engine.
Replaces deprecated cgi transport with standard library email.parser.BytesParser,
provides transactional admission, bounded capacity, atomic revisioned artifacts,
and structured error envelopes.
"""

from __future__ import annotations

import json
from dataclasses import asdict
import os
import socket
import time
import mimetypes
import ipaddress
import signal
import secrets
import uuid
import threading
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from . import config
from .local_app import dashboard_identity, dashboard_url, matching_dashboard, open_dashboard, wait_for_dashboard
from .artifacts import FINAL_DELIVERABLES, get_artifact_file, list_revisions, load_manifest
from .ats import extract_jd_keywords, score_cv_against_jd
from .diagnostics import format_safe_error, sanitize_diagnostic_message
from .review import DraftVersion, read_review_history
from .pdf_backend import pdf_capabilities
from .intake import parse_questionnaire_fields, questionnaire_fields_from_text
from .pipeline import (
    JobState,
    _claim_to_dict,
    _job_config,
    _load_job_source_records,
    _load_original_source_records,
    _load_job_source_text,
    _remove_cv_deliverables,
    format_verified_cv,
    run_pipeline,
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
from .service import (
    IdempotencyConflictError,
    InvalidJobStateError,
    JobNotFoundError,
    JobService,
    QueueCapacityExceededError,
)
from .state import (
    CorruptStateError,
    InvalidStateTransitionError,
    SharedStorageLockError,
    StorageDirectoryLock,
    load_or_quarantine_state,
    DELIVERABLE_STATUSES,
    ACTIVE_STATUSES,
)
from .transport import (
    ErrorEnvelope,
    HeaderDeadlineReader,
    ParsedMultipart,
    UploadedFile,
    check_content_length,
    get_allowed_origin,
    parse_json_request,
    parse_multipart_request,
    read_request_body,
    sanitize_filename,
    send_error_response,
    send_json_response,
    validate_upload_extension,
)
from .verifier import generate_verification_report_md, verify_cv

# Earlier library callers import these names through the server module.
__all__ = ["JobState", "_job_config", "_claim_to_dict", "_load_job_source_text", "_remove_cv_deliverables", "format_verified_cv",
           "SourceRole", "compute_draft_revision", "compute_source_revision", "is_candidate_evidence", "is_preference_field",
           "validate_output_structure", "CorruptStateError", "InvalidStateTransitionError", "SharedStorageLockError", "StorageDirectoryLock",
           "ParsedMultipart", "UploadedFile", "sanitize_filename", "validate_upload_extension", "generate_verification_report_md", "verify_cv",
           "parse_questionnaire_fields", "extract_jd_keywords", "score_cv_against_jd", "list_revisions"]


BASE_DIR = Path(__file__).resolve().parent.parent


def _resolve_jobs_dir() -> Path:
    """Resolve storage jobs directory, preferring CV_ENGINE_JOBS_DIR when isolated."""
    env_dir = os.environ.get("CV_ENGINE_JOBS_DIR")
    if env_dir:
        p = Path(env_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p
    return BASE_DIR / "jobs"


JOBS_DIR = _resolve_jobs_dir()
WEB_DIR = Path(__file__).resolve().parent / "web"
MAX_JSON_BYTES = 2 * 1024 * 1024

JOB_EXECUTOR: Any = None
JOB_ADMISSION: Any = None

_DEFAULT_SERVICE: JobService | None = None
_SERVICE_LOCK = threading.Lock()


def set_jobs_dir(path: Path | str) -> Path:
    """Explicitly reconfigure active storage directory for isolation or testing (Finding 7)."""
    global JOBS_DIR, _DEFAULT_SERVICE
    JOBS_DIR = Path(path)
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    with _SERVICE_LOCK:
        if _DEFAULT_SERVICE is not None and _DEFAULT_SERVICE.jobs_dir != JOBS_DIR:
            try:
                _DEFAULT_SERVICE.stop()
            except Exception:
                pass
            _DEFAULT_SERVICE = JobService(JOBS_DIR, config.get_config())
    return JOBS_DIR


def get_service() -> JobService:
    """Return the currently configured JobService or initialize the default instance (Finding 10)."""
    global _DEFAULT_SERVICE
    with _SERVICE_LOCK:
        if _DEFAULT_SERVICE is None or _DEFAULT_SERVICE.jobs_dir != JOBS_DIR:
            _DEFAULT_SERVICE = JobService(JOBS_DIR, config.get_config())
        if JOB_EXECUTOR is not None:
            _DEFAULT_SERVICE.admission.executor = JOB_EXECUTOR
        elif getattr(_DEFAULT_SERVICE.admission.executor, "_shutdown", False):
            _DEFAULT_SERVICE.admission.executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="cv-worker")
        if JOB_ADMISSION is not None:
            _DEFAULT_SERVICE.admission.semaphore = JOB_ADMISSION
        if isinstance(JOBS, dict) and not isinstance(JOBS, _JobsProxy):
            for k, v in JOBS.items():
                if k not in _DEFAULT_SERVICE.jobs:
                    _DEFAULT_SERVICE.jobs[k] = v
        return _DEFAULT_SERVICE


def set_service(service: JobService | None) -> None:
    """Explicitly inject a JobService instance for dependency injection and tests (Finding 11)."""
    global _DEFAULT_SERVICE
    with _SERVICE_LOCK:
        _DEFAULT_SERVICE = service


class _JobsProxy(dict):
    """Dynamic proxy dictionary mapping to the active JobService jobs."""

    def __getitem__(self, key: str) -> JobState:
        return get_service().jobs[key]

    def __setitem__(self, key: str, value: JobState) -> None:
        get_service().jobs[key] = value

    def __delitem__(self, key: str) -> None:
        del get_service().jobs[key]

    def __contains__(self, key: object) -> bool:
        return key in get_service().jobs

    def __iter__(self):
        return iter(get_service().jobs)

    def __len__(self) -> int:
        return len(get_service().jobs)

    def get(self, key: str, default: Any = None) -> Any:
        return get_service().jobs.get(key, default)

    def values(self):
        return get_service().jobs.values()

    def items(self):
        return get_service().jobs.items()

    def keys(self):
        return get_service().jobs.keys()


JOBS = _JobsProxy()


def _restore_job_states(target_dir: Path | None = None) -> None:
    """Explicit restoration of job states without automatic import side-effects."""
    scan_dir = target_dir or JOBS_DIR
    if not scan_dir.is_dir():
        return
    for state_file in scan_dir.glob("*/job_state.json"):
        job = load_or_quarantine_state(state_file)
        if job:
            if isinstance(JOBS, dict):
                JOBS[job.job_id] = job
            try:
                get_service().jobs[job.job_id] = job
            except Exception:
                pass


def _submit_job(job: JobState, submitted_key: str = "") -> None:
    """Submit a JobState directly using the configured or patched executor & admission."""
    executor = JOB_EXECUTOR
    admission = JOB_ADMISSION
    if executor is None or admission is None:
        svc = get_service()
        executor = executor or svc.admission.executor
        admission = admission or svc.admission.semaphore

    with job.lock:
        if job.status in {"queued", "running"}:
            raise ValueError("This job is already running.")
        if not admission.acquire(blocking=False):
            raise RuntimeError("The job queue is full. Try again after an active job completes.")
        previous_status = job.status
        try:
            job.status = "queued"
            job._persist()

            def _runner():
                try:
                    run_pipeline(job, job.options, submitted_key)
                finally:
                    admission.release()

            executor.submit(_runner)
        except Exception:
            job.status = previous_status
            admission.release()
            raise


# ── URL & Endpoint Validation ─────────────────────────────────────────────────

def _validate_endpoint_override(raw_url: str) -> str:
    """Allow a caller endpoint only when it is an absolute safe HTTP(S) URL."""
    parsed = urllib.parse.urlparse(raw_url.strip())
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname or
            parsed.username or parsed.password or parsed.query or parsed.fragment):
        raise ValueError("Custom endpoint must be an absolute HTTP(S) URL without embedded credentials.")
    if parsed.scheme != "https" and parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("Custom endpoints must use HTTPS unless they target localhost.")
    return parsed.geturl().rstrip("/")


def _job_options(fields: dict[str, str]) -> tuple[dict[str, Any], str]:
    """Validate options from request fields; return options dict and submitted key."""
    provider = fields.get("provider", "openai")
    if provider not in config.SUPPORTED_PROVIDERS:
        raise ValueError("Unsupported LLM provider.")
    base_url = fields.get("base_url", "").strip()
    submitted_key = fields.get("api_key", "").strip()
    if base_url and provider not in {"openai", "custom", "agentrouter", "openrouter"}:
        raise ValueError("A custom endpoint is supported only by OpenAI-compatible providers.")
    if base_url and not submitted_key:
        raise ValueError("A custom endpoint requires an API key supplied for that endpoint.")
    layout = {}
    for name, default, lower, upper in (("target_pages", 2, 1, 3), ("max_cv_words", 1200, 100, 5000)):
        try:
            number = int(fields.get(name, str(default)))
        except ValueError:
            raise ValueError(f"{name} must be an integer in {lower}–{upper}.") from None
        if not lower <= number <= upper:
            raise ValueError(f"{name} must be in {lower}–{upper}.")
        layout[name] = number
    language = fields.get("output_language", "en")
    direction = fields.get("direction", "auto")
    tone = fields.get("tone", "professional")
    if language not in {"en", "ar", "mixed"} or direction not in {"auto", "ltr", "rtl"} or tone not in {"professional", "modern", "executive"}:
        raise ValueError("Choose a supported language, direction and tone.")
    return {
        **layout, "output_language": language, "direction": direction,
        "provider": provider,
        "tone": tone,
        "base_url": _validate_endpoint_override(base_url) if base_url else "",
        "model": fields.get("model", "").strip(),
        "skip_research": fields.get("skip_research") in ["true", "True", "1"],
        "strict_verifier": True,
        "generate_pdf": fields.get("generate_pdf") in ["true", "True", "1"],
    }, submitted_key


# ── Reformat Entry Point ──────────────────────────────────────────────────────

def reformat_job(job: JobState, markdown: str) -> tuple[dict[str, Any], int]:
    """Delegate draft reformatting to JobService with capacity, verification, and revision gates."""
    return get_service().reformat_job(job, markdown)


# ── HTTP Request Handler ──────────────────────────────────────────────────────

class CVEngineHandler(BaseHTTPRequestHandler):

    @property
    def service(self) -> JobService:
        server_svc = getattr(self.server, "service", None)
        return server_svc or get_service()

    def setup(self) -> None:
        super().setup()
        self.correlation_id = uuid.uuid4().hex
        # Finding 8: Bounded socket timeout for headers and client connection
        if self.request is not None:
            try:
                self.request.settimeout(30.0)
            except Exception:
                pass
        self.rfile = HeaderDeadlineReader(
            self.rfile, self.connection, getattr(self.server, "request_timeout", 30.0)
        )

    def _get_allowed_origin(self) -> str | None:
        return get_allowed_origin(self.headers.get("Origin"), self.headers.get("Host"))

    def _set_cors_headers(self) -> None:
        allowed = self._get_allowed_origin()
        if allowed:
            self.send_header("Access-Control-Allow-Origin", allowed)
        self.send_header("Vary", "Origin")

    def _send_json(self, data: dict[str, Any], status: int = 200) -> None:
        if status >= 400:
            data = {**data, "correlation_id": self.correlation_id}
        try:
            send_json_response(self, status, data)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True

    def _read_json_body(self):
        return parse_json_request(self.rfile, self.headers, MAX_JSON_BYTES, timeout_s=getattr(self.server, "request_timeout", 30.0))

    def end_headers(self) -> None:
        self.send_header("X-Request-ID", self.correlation_id)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "same-origin")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        super().end_headers()

    def do_OPTIONS(self) -> None:
        self.send_response(200)
        self._set_cors_headers()
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, Idempotency-Key")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if not self._local_boundary():
            return
        if parsed.path in {"/api/status", "/api/results", "/api/download", "/api/review"}:
            job_id = urllib.parse.parse_qs(parsed.query).get("job_id", [""])[0]
            try:
                with self.service.job_access(job_id):
                    self._dispatch_get()
            except JobNotFoundError:
                self._send_json({"error": "Job not found", "code": "NOT_FOUND"}, 404)
            except (InvalidJobStateError, QueueCapacityExceededError) as exc:
                self._send_json({"error": str(exc), "code": "JOB_UNAVAILABLE"}, 503)
            return
        self._dispatch_get()

    def _local_boundary(self) -> bool:
        try:
            host = urllib.parse.urlsplit("http://" + self.headers.get("Host", "")).hostname
        except ValueError:
            host = None
        if host not in {"localhost", "127.0.0.1", "::1"}:
            self._send_json({"error": "Local mode requires a localhost dashboard address", "code": "LOCAL_BOUNDARY"}, 403)
            return False
        return True

    def _dispatch_get(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query)

        if path in {"/api.js", "/app.js", "/dashboard.css"}:
            asset = WEB_DIR / path.lstrip("/")
            if not asset.is_file():
                self.send_error(404, "Static asset unavailable")
                return
            content = asset.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", (mimetypes.guess_type(asset.name)[0] or "text/plain") + "; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
            return

        if path in {"/health", "/ready", "/api/capabilities"}:
            with self.service.jobs_lock:
                active = sum(job.status in ACTIVE_STATUSES for job in self.service.jobs.values())
            ready = self.service._started and self.service.storage_lock.is_held and not self.service._stopping
            response = {
                **dashboard_identity(self.service.jobs_dir),
                "status": "ready" if ready else "not_ready", "mode": "local",
                "queue": {"admitted": active, "capacity": self.service.config.max_admitted_jobs, "workers": self.service.config.max_workers},
            }
            if path == "/api/capabilities":
                response.update({"formats": sorted(config.ALLOWED_UPLOAD_EXTENSIONS),
                                 "limits": asdict(self.service.limits), "providers": list(config.SUPPORTED_PROVIDERS),
                                 "defaults": self.service.config.effective_config(),
                                 "pdf": pdf_capabilities(self.service.config.pdf_backend),
                                 "research": "operator-designated company page only"})
                response.update({"retention_days": self.service.config.retention_days, "deletion_available": True,
                                 "max_loaded_jobs": self.service.config.max_loaded_jobs})
            self._send_json(response, 200 if ready else 503)
            return

        if path == "/api/review":
            job_id = query.get("job_id", [""])[0]
            with self.service.jobs_lock:
                job = self.service.get_job(job_id)
            if job is None:
                self._send_json({"error": "Job not found", "code": "NOT_FOUND"}, 404)
                return
            with job.lock:
                try:
                    originals = _load_original_source_records(job.job_dir)
                    active_records = _load_job_source_records(job.job_dir)
                    history = read_review_history(job.job_dir)
                except ProvenanceIntegrityError as exc:
                    self._send_json({"error": format_safe_error(exc), "code": "INTEGRITY_ERROR"}, 403)
                    return
                self._send_json({"job_id": job.job_id, "artifact_revision": job.artifact_revision,
                                  "job_context": self.service.job_context(job),
                                 "source_revision": job.source_revision, "draft_revision": job.draft_revision,
                                 "claims": job.claims, "sources": [record.to_dict() for record in active_records],
                                 "original_sources": [record.to_dict() for record in originals], "history": history})
            return

        # Static Dashboard Home
        if path == "/" or path == "/index.html":
            index_path = WEB_DIR / "index.html"
            if index_path.exists():
                content = index_path.read_bytes().replace(b"__CV_ENGINE_TOKEN__", self.service.browser_token.encode("ascii"))
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
            else:
                self.send_error(404, "Dashboard HTML file not found.")
            return

        # API: Status & Polling
        if path == "/api/status":
            job_id = query.get("job_id", [""])[0]
            if not isinstance(job_id, str) or not job_id:
                self._send_json({"error": "Job not found", "code": "NOT_FOUND"}, 404)
                return

            with self.service.jobs_lock:
                job = self.service.get_job(job_id)
            if not job:
                self._send_json({"error": "Job not found", "code": "NOT_FOUND"}, 404)
                return

            with job.lock:
                try:
                    log_after = int(query.get("log_after", ["0"])[0])
                    if log_after < 0:
                        raise ValueError()
                except ValueError:
                    self._send_json({"error": "Log cursor must be a nonnegative integer", "code": "INVALID_CURSOR"}, 400)
                    return
                first_sequence = job.log_sequence - len(job.logs)
                reset_logs = log_after < first_sequence or log_after > job.log_sequence
                offset = 0 if reset_logs else max(0, log_after - first_sequence)
                self._send_json({
                    "job_id": job.job_id,
                    "status": job.status,
                    "current_step": job.current_step,
                    "completed_steps": job.completed_steps,
                    "logs": "\n".join(job.logs[offset:]),
                    "log_sequence": job.log_sequence,
                    "logs_reset": reset_logs,
                    "error": job.error_message,
                    "warnings": job.warnings,
                    "questionnaire": job.questionnaire,
                    "requires_api_key": job.requires_api_key,
                    "provider": job.options.get("provider", ""),
                    "job_context": self.service.job_context(job),
                    "state_revision": getattr(job, "state_revision", 1),
                    "artifact_revision": getattr(job, "artifact_revision", 0),
                    "roadmap_status": job.roadmap_status,
                    "roadmap_error": job.roadmap_error,
                    "created_at": job.created_at, "started_at": job.started_at,
                    "updated_at": job.updated_at, "finished_at": job.finished_at,
                    "phase_timings": job.phase_timings,
                })
            return

        # API: Results (supports optional ?revision=N) (Finding 1)
        if path == "/api/results":
            job_id = query.get("job_id", [""])[0]
            if not isinstance(job_id, str) or not job_id:
                self._send_json({"error": "Job not found", "code": "NOT_FOUND"}, 404)
                return

            with self.service.jobs_lock:
                job = self.service.get_job(job_id)
            if not job:
                self._send_json({"error": "Job not found", "code": "NOT_FOUND"}, 404)
                return

            rev_str = query.get("revision", [None])[0]
            requested_rev: int | None = None
            if rev_str is not None:
                try:
                    requested_rev = int(rev_str)
                except ValueError:
                    self._send_json({"error": f"Invalid revision identifier: '{rev_str}'", "code": "INVALID_REVISION"}, 400)
                    return

            with job.lock:
                output_dir = job.job_dir / "output"

                # Case A: Explicit revision request (?revision=N) (Finding 1)
                if requested_rev is not None:
                    rev_manifest = load_manifest(output_dir, revision=requested_rev)
                    if rev_manifest is None:
                        self._send_json({"error": f"Revision {requested_rev} not found", "code": "REVISION_NOT_FOUND"}, 404)
                        return

                    if rev_manifest.job_id != job.job_id:
                        self._send_json({"error": "Revision identity mismatch", "code": "INTEGRITY_ERROR"}, 403)
                        return
                    released = rev_manifest.deliverables_available
                    # Finding 1: Use validated artifact retrieval contract for previews, reports, and downloads
                    cv_md = ""
                    draft_md = ""

                    if released:
                        target_art = "cv_tailored.md" if "cv_tailored.md" in rev_manifest.artifacts else "draft_cv.md"
                        fpath, _, permitted = get_artifact_file(output_dir, target_art, revision=requested_rev)
                        if fpath is None or not permitted:
                            self._send_json({"error": f"Revision {requested_rev} preview integrity check failed", "code": "INTEGRITY_ERROR"}, 403)
                            return
                        cv_md = fpath.read_text(encoding="utf-8")
                    else:
                        fpath, _, permitted = get_artifact_file(output_dir, "draft_cv.md", revision=requested_rev)
                        if fpath is None or not permitted:
                            self._send_json({"error": f"Revision {requested_rev} draft preview integrity check failed", "code": "INTEGRITY_ERROR"}, 403)
                            return
                        draft_md = fpath.read_text(encoding="utf-8")

                    gap_text = ""
                    if "gap_analysis.md" in rev_manifest.artifacts:
                        gap_path, _, gap_permitted = get_artifact_file(output_dir, "gap_analysis.md", revision=requested_rev)
                        if (gap_path is None or not gap_permitted) and released:
                            self._send_json({"error": f"Revision {requested_rev} gap analysis integrity check failed", "code": "INTEGRITY_ERROR"}, 403)
                            return
                        elif gap_path is not None and gap_permitted:
                            gap_text = gap_path.read_text(encoding="utf-8")

                    pdf_avail = released and get_artifact_file(output_dir, "cv_tailored.pdf", revision=requested_rev)[2]

                    # Return strictly revision-bound audit data (Finding 1: never borrow current mutable state)
                    rev_status = "completed" if released else ("blocked_structure" if not rev_manifest.structural_valid else "blocked_hallucination")
                    rev_err = "" if released else ("Revision unverified: " + ", ".join(rev_manifest.blocking_issues + rev_manifest.exclusion_issues))

                    self._send_json({
                        "job_id": job.job_id,
                        "job_context": self.service.job_context(job),
                        "status": rev_status,
                        "ats_before": getattr(rev_manifest, "ats_before", 0.0),
                        "ats_after": getattr(rev_manifest, "ats_after", 0.0),
                        "matched_keywords": getattr(rev_manifest, "matched_keywords", []),
                        "missing_keywords": getattr(rev_manifest, "missing_keywords", []),
                        "claims": getattr(rev_manifest, "claims", []),
                        "source_revision": rev_manifest.source_revision,
                        "draft_revision": rev_manifest.draft_revision,
                        "cv_markdown": cv_md,
                        "draft_markdown": draft_md,
                        "gap_analysis": gap_text,
                        "error": rev_err,
                        "warnings": getattr(rev_manifest, "warnings", []) or (rev_manifest.blocking_issues + rev_manifest.exclusion_issues),
                        "deliverables_available": released,
                        "pdf_available": pdf_avail,
                        "artifact_revision": rev_manifest.artifact_revision,
                        "state_revision": rev_manifest.state_revision,
                        "legacy_audit_unavailable": getattr(rev_manifest, "legacy_audit_unavailable", False),
                        **rev_manifest.audit_context,
                    })
                    return

                # Case B: Latest/Current attempt request (no revision parameter) (Finding 1)
                # Must reflect the CURRENT state of the job!
                is_currently_deliverable = (
                    job.status in DELIVERABLE_STATUSES
                    and job.verification_passed
                    and getattr(job, "coverage_ok", True)
                )

                top_manifest = load_manifest(output_dir, revision=None)
                cv_md = ""
                draft_md = job.cv_markdown if not is_currently_deliverable else ""
                pdf_avail = False
                if is_currently_deliverable:
                    if (
                        top_manifest is None or top_manifest.job_id != job.job_id
                        or top_manifest.artifact_revision != job.artifact_revision
                        or not top_manifest.deliverables_available
                    ):
                        self._send_json({"error": "Current revision manifest is unavailable or inconsistent", "code": "INTEGRITY_ERROR"}, 403)
                        return
                    target_art = "cv_tailored.md" if "cv_tailored.md" in top_manifest.artifacts else "draft_cv.md"
                    preview, _, permitted = get_artifact_file(output_dir, target_art)
                    if preview is None or not permitted:
                        self._send_json({"error": "Current preview integrity check failed", "code": "INTEGRITY_ERROR"}, 403)
                        return
                    cv_md = preview.read_text(encoding="utf-8")
                    pdf_avail = get_artifact_file(output_dir, "cv_tailored.pdf")[2]

                gap_text = ""
                if is_currently_deliverable and job.roadmap_status == "available":
                    gap_path, _, gap_permitted = get_artifact_file(output_dir, "gap_analysis.md")
                    if gap_path is None or not gap_permitted:
                        self._send_json({"error": "Roadmap integrity check failed", "code": "INTEGRITY_ERROR"}, 403)
                        return
                    gap_text = gap_path.read_text(encoding="utf-8")

                self._send_json({
                    "job_id": job.job_id,
                    "job_context": self.service.job_context(job),
                    "status": job.status,
                    "ats_before": job.ats_before,
                    "ats_after": job.ats_after,
                    "matched_keywords": job.matched_keywords,
                    "missing_keywords": job.missing_keywords,
                    "claims": job.claims,
                    "source_revision": getattr(job, "source_revision", ""),
                    "draft_revision": getattr(job, "draft_revision", ""),
                    "cv_markdown": cv_md,
                    "draft_markdown": draft_md,
                    "gap_analysis": gap_text,
                    "roadmap_status": job.roadmap_status,
                    "roadmap_error": job.roadmap_error,
                    "coverage_report": job.coverage_report,
                    "research": job.research,
                    "review_history": job.review_history,
                    "error": job.error_message,
                    "warnings": job.warnings,
                    "deliverables_available": is_currently_deliverable,
                    "pdf_available": pdf_avail,
                    "available_artifacts": list(top_manifest.artifacts) if top_manifest and top_manifest.artifact_revision == job.artifact_revision else [],
                    "artifact_revision": getattr(job, "artifact_revision", 0),
                    "state_revision": getattr(job, "state_revision", 1),
                })
            return

        # API: Download deliverable (supports optional ?revision=N) (Findings 1 & 2)
        if path == "/api/download":
            job_id = query.get("job_id", [""])[0]
            filename = query.get("file", ["cv_tailored.docx"])[0]
            rev_str = query.get("revision", [None])[0]

            if not isinstance(job_id, str) or not job_id:
                self.send_error(404, "Job not found")
                return

            with self.service.jobs_lock:
                job = self.service.get_job(job_id)
            if not job:
                self.send_error(404, "Job not found")
                return

            requested_rev: int | None = None
            if rev_str is not None:
                try:
                    requested_rev = int(rev_str)
                except ValueError:
                    self.send_error(400, "Invalid revision identifier")
                    return

            safe_name = os.path.basename(filename)
            output_dir = job.job_dir / "output"

            # If requesting latest (requested_rev is None), gate by CURRENT job state! (Finding 1)
            if requested_rev is None and safe_name in FINAL_DELIVERABLES:
                with job.lock:
                    if job.status not in DELIVERABLE_STATUSES or not job.verification_passed:
                        self.send_error(403, "This file is unavailable until the CV passes verification")
                        return

            file_path, manifest, is_permitted = get_artifact_file(
                output_dir,
                filename=safe_name,
                revision=requested_rev,
            )

            if manifest is not None and manifest.job_id != job.job_id:
                is_permitted = False
            if not is_permitted:
                self.send_error(403, "This file is unavailable until the CV passes verification")
                return

            if file_path is None or not file_path.is_file():
                self.send_error(404, f"File {safe_name} not found in job output")
                return

            content = file_path.read_bytes()
            content_type = "application/octet-stream"
            if safe_name.endswith(".pdf"):
                content_type = "application/pdf"
            elif safe_name.endswith(".docx"):
                content_type = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            elif safe_name.endswith(".json"):
                content_type = "application/json; charset=utf-8"
            elif safe_name.endswith(".md") or safe_name.endswith(".txt"):
                content_type = "text/markdown; charset=utf-8"

            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Disposition", f'attachment; filename="{safe_name}"')
            self.send_header("Content-Length", str(len(content)))
            self._set_cors_headers()
            self.end_headers()
            self.wfile.write(content)
            return

        self.send_error(404, "Path not found")

    def do_POST(self) -> None:
        self._mutation_request = None
        if not self._local_boundary():
            return
        if not secrets.compare_digest(self.headers.get("X-CV-Engine-Token", "").encode("utf-8"),
                                      self.service.browser_token.encode("ascii")):
            self._send_json({"error": "Dashboard session changed. Reload the page before retrying; keep a copy of unsaved edits.",
                             "code": "SESSION_REQUIRED"}, 403)
            return
        path = urllib.parse.urlparse(self.path).path
        if path not in {"/api/review", "/api/retry-roadmap", "/api/submit-questionnaire", "/api/reformat"}:
            self._dispatch_post()
            return
        origin = self.headers.get("Origin")
        if origin and origin.rstrip("/") != "http://" + self.headers.get("Host", ""):
            self._send_json({"error": "This action requires the dashboard's origin", "code": "ORIGIN_REJECTED"}, 403)
            return
        request, error = self._read_json_body()
        if error:
            send_error_response(self, error)
            return
        if not isinstance(request.get("job_id"), str):
            self._send_json({"error": "Job ID must be text", "code": "INVALID_INPUT"}, 400)
            return
        try:
            with self.service.job_access(request["job_id"]):
                self._mutation_request = request
                self._dispatch_post()
        except JobNotFoundError:
            self._send_json({"error": "Job not found", "code": "NOT_FOUND"}, 404)
        except InvalidJobStateError as exc:
            self._send_json({"error": str(exc), "code": "JOB_UNAVAILABLE"}, 409)
        except QueueCapacityExceededError as exc:
            self._send_json({"error": str(exc), "code": "QUEUE_FULL"}, 503)
        finally:
            self._mutation_request = None

    def _read_mutation_json(self):
        return self._mutation_request, None

    def _dispatch_post(self) -> None:
        if not self._local_boundary():
            return
        parsed_url = urllib.parse.urlparse(self.path)
        path = parsed_url.path

        if path == "/api/delete-job":
            origin = self.headers.get("Origin")
            if origin and origin.rstrip("/") != "http://" + self.headers.get("Host", ""):
                self._send_json({"error": "Deletion requires the dashboard origin", "code": "ORIGIN_REJECTED"}, 403)
                return
            request, error = self._read_json_body()
            if error:
                send_error_response(self, error)
                return
            job_id = request.get("job_id")
            if not isinstance(job_id, str):
                self._send_json({"error": "Supply a job ID", "code": "INVALID_INPUT"}, 400)
                return
            try:
                self.service.delete_job(job_id)
            except JobNotFoundError:
                self._send_json({"error": "Job not found", "code": "NOT_FOUND"}, 404)
                return
            except InvalidJobStateError as exc:
                self._send_json({"error": str(exc), "code": "JOB_BUSY"}, 409)
                return
            except (OSError, ValueError) as exc:
                self._send_json({"error": format_safe_error(exc), "code": "DELETION_FAILED"}, 500)
                return
            self._send_json({"status": "deleted", "job_id": job_id})
            return

        origin = self.headers.get("Origin")
        if origin and origin.rstrip("/") != "http://" + self.headers.get("Host", ""):
            self._send_json({"error": "This action requires the dashboard's origin", "code": "ORIGIN_REJECTED"}, 403)
            return

        if path == "/api/shutdown":
            request, error = self._read_json_body()
            if error:
                send_error_response(self, error)
                return
            try:
                self.service.begin_dashboard_shutdown()
            except InvalidJobStateError as exc:
                self._send_json({"error": str(exc), "code": "ENGINE_BUSY"}, 409)
                return
            self._send_json({"status": "stopping"}, 202)
            threading.Thread(target=self.server.shutdown, name="cv-shutdown", daemon=True).start()
            return

        if path in {"/api/review", "/api/retry-roadmap"}:
            request, error = self._read_mutation_json()
            if error:
                send_error_response(self, error)
                return
            job_id = request.get("job_id")
            if not isinstance(job_id, str):
                self._send_json({"error": "Job ID must be text", "code": "INVALID_INPUT"}, 400)
                return
            with self.service.jobs_lock:
                job = self.service.get_job(job_id)
            if job is None:
                self._send_json({"error": "Job not found", "code": "NOT_FOUND"}, 404)
                return
            if path == "/api/review":
                markdown = request.get("markdown", job.cv_markdown)
                change = request.get("review")
                if not isinstance(markdown, str) or not markdown.strip() or not isinstance(change, dict):
                    self._send_json({"error": "Supply draft text and a factual review object", "code": "INVALID_REVIEW"}, 400)
                    return
                response, status = self.service.review_job(job, markdown, change)
                self._send_json(response, status)
            else:
                revision = request.get("artifact_revision")
                key = request.get("api_key", "")
                if type(revision) is not int or not isinstance(key, str):
                    self._send_json({"error": "Supply a revision number and optional API key", "code": "INVALID_INPUT"}, 400)
                    return
                try:
                    self.service.retry_roadmap(job, revision, key)
                except QueueCapacityExceededError:
                    self._send_json({"error": "Queue full; retry shortly", "code": "QUEUE_FULL"}, 503)
                    return
                except (ValueError, InvalidJobStateError) as exc:
                    self._send_json({"error": sanitize_diagnostic_message(str(exc)), "code": "INVALID_STATE"}, 409)
                    return
                except Exception as exc:
                    self._send_json({"error": format_safe_error(exc), "code": "ROADMAP_RETRY_FAILED"}, 500)
                    return
                self._send_json({"status": "generating_roadmap", "job_id": job.job_id}, 202)
            return

        # API: Run Pipeline (Multipart upload) (Finding 11: Production-unified path)
        if path == "/api/run":
            content_type = self.headers.get("Content-Type", "")
            if not content_type.lower().startswith("multipart/form-data"):
                self._send_json({"error": "Expected multipart/form-data", "code": "UNSUPPORTED_MEDIA_TYPE"}, 400)
                return

            content_length, err = check_content_length(self.headers, config.MAX_UPLOAD_BYTES)
            if err:
                send_error_response(self, err)
                return

            assert content_length is not None
            body, err = read_request_body(self.rfile, content_length, config.MAX_UPLOAD_BYTES, timeout_s=getattr(self.server, "request_timeout", 30.0))
            if err:
                send_error_response(self, err)
                return

            assert body is not None
            parsed_req, err = parse_multipart_request(body, content_type, self.service.limits)
            if err:
                send_error_response(self, err)
                return

            assert parsed_req is not None
            # Validate file presence and counts
            cv_files = parsed_req.files.get("cv_file", [])
            jd_files = parsed_req.files.get("jd_file", [])
            if len(cv_files) > 1 or len(jd_files) > 1:
                self._send_json({"error": "Supply only one CV and one job description", "code": "MULTIPLE_FILES"}, 400)
                return
            if not cv_files:
                self._send_json({"error": "A CV file is required", "code": "CV_REQUIRED"}, 400)
                return

            # Validate options
            try:
                options, submitted_key = _job_options(parsed_req.fields)
            except ValueError as exc:
                self._send_json({"error": format_safe_error(exc), "code": "INVALID_OPTION"}, 400)
                return

            idempotency_key = self.headers.get("Idempotency-Key")

            # Route submission uniformly through JobService (Finding 11: No test-bypass branch)
            try:
                job, is_replayed = self.service.submit_job(
                    parsed=parsed_req,
                    options=options,
                    submitted_key=submitted_key,
                    idempotency_key=idempotency_key,
                )
            except QueueCapacityExceededError as exc:
                send_error_response(
                    self,
                    ErrorEnvelope(str(exc), code="QUEUE_FULL", status_code=503),
                    extra_headers={"Retry-After": "5"},
                )
                return
            except IdempotencyConflictError as exc:
                send_error_response(
                    self,
                    ErrorEnvelope(str(exc), code="IDEMPOTENCY_CONFLICT", status_code=409),
                )
                return
            except Exception as exc:
                err_code = "BAD_REQUEST"
                status_code = 400
                if "PayloadTooLargeError" in type(exc).__name__:
                    err_code = "PAYLOAD_TOO_LARGE"
                    status_code = 413
                self._send_json({"error": format_safe_error(exc), "code": err_code}, status_code)
                return

            self._send_json({"job_id": job.job_id, "status": job.status, "replayed": is_replayed,
                             "job_context": self.service.job_context(job)})
            return

        # API: Submit Questionnaire Answers (Finding 6: Unified admission)
        if path == "/api/submit-questionnaire":
            data, err = self._read_mutation_json()
            if err:
                send_error_response(self, err)
                return

            assert data is not None
            job_id = data.get("job_id")
            answers = data.get("answers", "")
            submitted_key = data.get("api_key", "")

            if not isinstance(job_id, str):
                self._send_json({"error": "Job ID must be text", "code": "INVALID_INPUT"}, 400)
                return

            with self.service.jobs_lock:
                job = self.service.get_job(job_id)
            if not isinstance(job_id, str) or not job_id or not job:
                self._send_json({"error": "Job not found", "code": "NOT_FOUND"}, 404)
                return

            with job.lock:
                if job.status not in ("needs_info", "awaiting_input"):
                    self._send_json({"error": "Questionnaire answers can only resume a job waiting for information", "code": "INVALID_STATE"}, 409)
                    return
                if not isinstance(submitted_key, str):
                    self._send_json({"error": "API key must be text", "code": "INVALID_INPUT"}, 400)
                    return
                try:
                    fields = questionnaire_fields_from_text(answers if isinstance(answers, str) else json.dumps(answers))
                except (ValueError, TypeError):
                    self._send_json({"error": "Answers must map questionnaire fields to text", "code": "INVALID_INPUT"}, 400)
                    return
                allowed_fields = {question["field_name"] for question in job.questionnaire}
                if not fields or not set(fields) <= allowed_fields:
                    self._send_json({"error": "Supply answers for the current questionnaire fields", "code": "INVALID_INPUT"}, 400)
                    return
                if job.requires_api_key and not submitted_key.strip():
                    self._send_json({"error": "Resubmitting this job requires the API key used for the original request", "code": "KEY_REQUIRED"}, 400)
                    return

            try:
                self.service.resume_questionnaire(job_id, fields, submitted_key.strip())
            except QueueCapacityExceededError as exc:
                self._send_json({"error": format_safe_error(exc), "code": "QUEUE_FULL"}, 503)
                return
            except Exception as exc:
                self._send_json({"error": format_safe_error(exc), "code": "BAD_REQUEST"}, 400)
                return

            self._send_json({"status": "resumed"})
            return

        # API: Reformat modified CV markdown (Finding 6: Unified admission)
        if path == "/api/reformat":
            data, err = self._read_mutation_json()
            if err:
                send_error_response(self, err)
                return

            assert data is not None
            job_id = data.get("job_id")
            markdown = data.get("markdown", "")

            if not isinstance(job_id, str):
                self._send_json({"error": "Job ID must be text", "code": "INVALID_INPUT"}, 400)
                return

            with self.service.jobs_lock:
                job = self.service.get_job(job_id)
            if not isinstance(job_id, str) or not job_id or not job:
                self._send_json({"error": "Job not found", "code": "NOT_FOUND"}, 404)
                return

            if not isinstance(markdown, str) or not markdown.strip():
                self._send_json({"error": "Markdown must be non-empty text", "code": "INVALID_INPUT"}, 400)
                return

            try:
                version = DraftVersion.from_dict(data.get("expected_version"))
            except (TypeError, ValueError) as exc:
                self._send_json({"error": str(exc), "code": "INVALID_VERSION"}, 400)
                return
            response, status = self.service.reformat_draft(job, markdown, version)
            self._send_json(response, status)
            return

        self.send_error(404, "Path not found")


# ── Server Lifecycle & Launcher ───────────────────────────────────────────────

class CVEngineServer(ThreadingHTTPServer):
    """Threading HTTPServer with request concurrency limits and tracked socket cleanup (Findings 6 & 10)."""

    def __init__(
        self,
        server_address: tuple[str, int],
        RequestHandlerClass: type,
        service: JobService | None = None,
        max_active_requests: int = 16,
        request_timeout: float = 30.0,
    ) -> None:
        super().__init__(server_address, RequestHandlerClass)
        self.service = service
        self.max_active_requests = max_active_requests
        self.request_timeout = request_timeout
        self._active_req_sem = threading.BoundedSemaphore(max_active_requests)
        self._active_sockets: set[Any] = set()
        self._sockets_lock = threading.Lock()

    def process_request(self, request: Any, client_address: Any) -> None:
        with self._sockets_lock:
            self._active_sockets.add(request)
        acquired = self._active_req_sem.acquire(blocking=False)
        if not acquired:
            try:
                busy_body = b'{"error":"Server saturated: maximum concurrent requests reached","code":"SERVER_BUSY"}'
                busy_headers = (
                    b"HTTP/1.1 503 Service Unavailable\r\n"
                    b"Content-Type: application/json\r\n"
                    b"Retry-After: 5\r\n"
                )
                resp = busy_headers + f"Content-Length: {len(busy_body)}\r\nConnection: close\r\n\r\n".encode("ascii") + busy_body
                request.sendall(resp)
                try:
                    request.shutdown(socket.SHUT_WR)
                    rejection_deadline = time.monotonic() + 0.05
                    remaining = 16384
                    while remaining:
                        allowance = rejection_deadline - time.monotonic()
                        if allowance <= 0:
                            break
                        request.settimeout(allowance)
                        discarded = request.recv(min(4096, remaining))
                        if not discarded:
                            break
                        remaining -= len(discarded)
                except OSError:
                    pass
            except Exception:
                pass
            finally:
                self.close_request(request)
            return

        try:
            super().process_request(request, client_address)
        except Exception:
            self._active_req_sem.release()
            self.close_request(request)
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._active_req_sem.release()

    def close_request(self, request: Any) -> None:
        with self._sockets_lock:
            self._active_sockets.discard(request)
        super().close_request(request)

    def shutdown(self) -> None:
        with self._sockets_lock:
            for s in list(self._active_sockets):
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except Exception:
                    pass
                try:
                    s.close()
                except Exception:
                    pass
            self._active_sockets.clear()
        super().shutdown()


def _validate_dashboard_bind(host: str, svc: JobService) -> None:
    config.validate_runtime_settings(svc.config)
    if svc.config.access_mode != "local":
        raise ValueError("This release supports local single-operator access. Authenticated remote hosting is not implemented.")
    loopback = host == "localhost"
    try:
        loopback = loopback or ipaddress.ip_address(host).is_loopback
    except ValueError:
        pass
    if not loopback and not (host == "0.0.0.0" and Path("/.dockerenv").exists()):
        raise ValueError("Local mode must bind to a loopback address. Container access must be published on host localhost.")


def create_server(
    host: str = "127.0.0.1",
    port: int = 5000,
    service: JobService | None = None,
    max_active_requests: int = 16,
    request_timeout: float = 30.0,
) -> CVEngineServer:
    """Bind before taking storage ownership, so a port conflict cannot restore or lock jobs."""
    svc = service or get_service()
    _validate_dashboard_bind(host, svc)
    server = CVEngineServer(
        (host, port),
        CVEngineHandler,
        service=svc,
        max_active_requests=max_active_requests,
        request_timeout=request_timeout,
    )
    try:
        if not svc._started:
            svc.start(restore=True)
    finally:
        if not svc._started:
            server.server_close()
            if svc.storage_lock.is_held:
                svc.stop()
    return server


def start_server(host: str = "127.0.0.1", port: int = 5000, open_browser: bool = True, service: JobService | None = None):
    svc = service or get_service()
    _validate_dashboard_bind(host, svc)
    identity = dashboard_identity(svc.jobs_dir)
    url = dashboard_url(host, port)
    if port and matching_dashboard(url, identity):
        print(f"Reusing CV Engine for this workspace at {url}")
        if open_browser:
            open_dashboard(url)
        return
    server = create_server(host=host, port=port, service=svc)
    url = dashboard_url(host, server.server_port)
    if threading.current_thread() is threading.main_thread():
        def terminate(_signum, _frame):
            threading.Thread(target=server.shutdown, daemon=True).start()
        signal.signal(signal.SIGTERM, terminate)
    serving = threading.Thread(target=server.serve_forever, name="cv-http", daemon=True)
    serving.start()
    try:
        wait_for_dashboard(url, identity)
        print(f"\nCV Engine ready at {url}\nKeep this terminal open. Stop from the dashboard when idle, or press Ctrl+C.\n", flush=True)
        if open_browser:
            open_dashboard(url)
        while serving.is_alive():
            serving.join(.5)
    except KeyboardInterrupt:
        print("\nStopping server...")
    finally:
        server.shutdown()
        serving.join()
        server.server_close()
        svc.stop()
