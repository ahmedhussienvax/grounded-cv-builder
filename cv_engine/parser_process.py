"""Credential-free subprocess boundary for untrusted native document libraries.

OCR provider calls stay in the parent job context. A document's native parsing
allowance includes child startup and all native extraction/rendering operations;
time spent waiting for provider OCR is governed by the separate job deadline.
"""

from __future__ import annotations

import base64
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import sys
import time

from .budget import get_job_budget
from . import limits as ingestion


_OPERATIONS = frozenset({
    "validate_pdf", "validate_docx", "validate_image", "pdf_extract",
    "pdf_render", "docx_extract",
})
_RUNTIME_ENV = frozenset({
    "SYSTEMROOT", "WINDIR", "PATH", "PATHEXT", "TEMP", "TMP",
    "APPDATA", "LOCALAPPDATA", "LANG", "LC_ALL",
})


def run_native_operation(
    operation: str,
    source: bytes | Path,
    limits: ingestion.IngestionLimits,
    *,
    timeout_s: float | None = None,
    filename: str = "document",
    **options,
):
    """Run one native operation without passing provider config or credentials."""
    if operation not in _OPERATIONS:
        raise ValueError("Unsupported native parser operation")
    if isinstance(source, bytes):
        ingestion.validate_file_bytes_limit(source, filename, limits=limits)
        source_data = {"bytes": base64.b64encode(source).decode("ascii")}
    else:
        source_data = {"path": str(Path(source).resolve())}
    allowance = limits.max_parse_time_s if timeout_s is None else timeout_s
    job_budget = get_job_budget()
    if job_budget is not None:
        job_budget.check_deadline("native document parser")
        allowance = min(allowance, job_budget.remaining_time())
    if not math.isfinite(allowance) or allowance <= 0:
        raise ingestion.ParserTimeoutError("Native document parsing allowance exhausted")
    request = {
        "operation": operation,
        "source": source_data,
        "limits": asdict(limits),
        "filename": Path(filename).name,
        "options": options,
    }
    environment = {k: v for k, v in os.environ.items() if k.upper() in _RUNTIME_ENV}
    environment["PYTHONIOENCODING"] = "utf-8"
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    status, stdout, _stderr = ingestion.run_with_hard_timeout(
        [sys.executable, "-m", "cv_engine.parser_worker"],
        allowance,
        stdin_data=json.dumps(request).encode("utf-8"),
        cwd=Path(__file__).resolve().parent.parent,
        env=environment,
        operation_name=operation,
    )
    if status != 0:
        raise ingestion.InvalidDocumentFormatError("Native document parser terminated unexpectedly")
    try:
        response = json.loads(stdout.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise ingestion.InvalidDocumentFormatError("Invalid native parser response") from exc
    if not response.get("ok"):
        error_classes = {
            cls.__name__: cls for cls in (
                ingestion.PayloadTooLargeError, ingestion.InvalidDocumentFormatError,
                ingestion.SuspiciousArchiveError, ingestion.ImageDecodeError,
                ingestion.ParserTimeoutError,
            )
        }
        exception = error_classes.get(response.get("error_type"), ingestion.InvalidDocumentFormatError)
        raise exception(response.get("error", "Native document parsing failed"))
    if job_budget is not None:
        job_budget.check_deadline("native parser completion")
    return response["result"]


class NativeParserSession:
    """Share one finite native allowance across a document's child operations."""

    def __init__(self, source: Path, limits: ingestion.IngestionLimits):
        self.source = Path(source)
        self.limits = limits
        self.remaining_s = limits.max_parse_time_s

    def call(self, operation: str, **options):
        started = time.monotonic()
        try:
            return run_native_operation(
                operation, self.source, self.limits,
                timeout_s=self.remaining_s, filename=self.source.name, **options,
            )
        finally:
            self.remaining_s -= time.monotonic() - started
