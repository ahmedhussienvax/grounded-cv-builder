"""
cv_engine/transport.py
──────────────────────
Zero-dependency HTTP transport, request parsers, and standardized error envelopes.
Replaces deprecated cgi / cgi.FieldStorage using email.parser.BytesParser.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from email.parser import BytesParser
from email.policy import default as default_email_policy
from http.server import BaseHTTPRequestHandler
import json
import os
import re
import time
import uuid
from typing import Any

from . import config
from .limits import IngestionLimits


# ── Standardized Error Envelope ───────────────────────────────────────────────

@dataclass
class ErrorEnvelope:
    """Standardized machine-readable and human-readable API error envelope."""
    error: str
    code: str = "BAD_REQUEST"
    status_code: int = 400
    correlation_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    details: Any = None
    blocking_issues: list[str] = field(default_factory=list)
    exclusion_issues: list[str] = field(default_factory=list)
    structural_issues: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    status: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Convert to dict, maintaining backward compatibility for existing consumers."""
        data: dict[str, Any] = {
            "error": self.error,
            "code": self.code,
            "correlation_id": self.correlation_id,
            "status_code": self.status_code,
        }
        if self.details is not None:
            data["details"] = self.details
        if self.blocking_issues:
            data["blocking_issues"] = self.blocking_issues
        if self.structural_issues:
            data["structural_issues"] = self.structural_issues
        if self.exclusion_issues:
            data["exclusion_issues"] = self.exclusion_issues
        if self.warnings:
            data["warnings"] = self.warnings
        if self.status:
            data["status"] = self.status
        return data


# ── Uploaded File & Request Container ─────────────────────────────────────────

@dataclass
class UploadedFile:
    field_name: str
    filename: str
    safe_name: str
    content: bytes
    content_type: str = ""
    size_bytes: int = 0


@dataclass
class ParsedMultipart:
    fields: dict[str, str]
    files: dict[str, list[UploadedFile]]
    bytes_read: int


# ── Filename & Path Sanitization ──────────────────────────────────────────────

def sanitize_filename(raw_name: str) -> str:
    """Strip path components and unsafe characters from an uploaded filename."""
    name = os.path.basename(raw_name)
    name = re.sub(r"[^\w.\- ]", "_", name)
    name = re.sub(r"[_ ]{2,}", "_", name).strip("_. ")
    return name or "upload"


def validate_upload_extension(filename: str) -> bool:
    """Check that the file extension is in the allowed upload set."""
    ext = os.path.splitext(filename)[1].lower()
    return ext in config.ALLOWED_UPLOAD_EXTENSIONS


# ── Request Body Parsers ──────────────────────────────────────────────────────

def check_content_length(headers: Any, max_bytes: int) -> tuple[int | None, ErrorEnvelope | None]:
    """Validate Content-Length header against configured limit."""
    length_str = headers.get("Content-Length")
    if length_str is None or not str(length_str).strip():
        return None, ErrorEnvelope(
            error="Content-Length header is required",
            code="LENGTH_REQUIRED",
            status_code=411,
        )

    try:
        content_length = int(str(length_str).strip())
    except (ValueError, TypeError):
        return None, ErrorEnvelope(
            error="Invalid Content-Length header",
            code="INVALID_HEADER",
            status_code=400,
        )

    if content_length <= 0:
        return None, ErrorEnvelope(
            error="Content-Length must be greater than 0",
            code="INVALID_HEADER",
            status_code=400,
        )

    if content_length > max_bytes:
        return None, ErrorEnvelope(
            error=f"Upload too large ({content_length} bytes). Maximum allowed: {max_bytes} bytes ({max_bytes // (1024 * 1024)} MB)",
            code="PAYLOAD_TOO_LARGE",
            status_code=413,
        )

    return content_length, None


class HeaderDeadlineReader:
    """Bound every header-line read by one absolute connection header deadline."""

    def __init__(self, stream: Any, connection: Any, timeout_s: float):
        self.stream = stream
        self.connection = connection
        self.deadline = time.monotonic() + timeout_s
        self.headers_complete = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self.stream, name)

    def readline(self, limit: int = -1) -> bytes:
        if self.headers_complete:
            return self.stream.readline(limit)
        chunks: list[bytes] = []
        while limit < 0 or len(chunks) < limit:
            remaining = self.deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Absolute request header deadline exceeded")
            self.connection.settimeout(remaining)
            chunk = self.stream.read1(1) if hasattr(self.stream, "read1") else self.stream.read(1)
            if time.monotonic() >= self.deadline:
                raise TimeoutError("Absolute request header deadline exceeded")
            if not chunk:
                break
            chunks.append(chunk)
            if chunk == b"\n":
                break
        line = b"".join(chunks)
        if line in (b"\r\n", b"\n"):
            self.headers_complete = True
        return line


def read_request_body(
    rfile: Any,
    content_length: int,
    max_bytes: int,
    timeout_s: float = 30.0,
) -> tuple[bytes | None, ErrorEnvelope | None]:
    """
    Read bounded request body bytes safely with an absolute monotonic deadline (Finding 6).
    Uses unbuffered read1 to prevent internal read loops from bypassing absolute deadlines.
    """
    if content_length > max_bytes:
        return None, ErrorEnvelope(
            error=f"Upload too large ({content_length} bytes). Maximum allowed: {max_bytes} bytes ({max_bytes // (1024 * 1024)} MB)",
            code="PAYLOAD_TOO_LARGE",
            status_code=413,
        )

    deadline = time.monotonic() + timeout_s
    sock = getattr(rfile, "_sock", None) or getattr(getattr(rfile, "raw", None), "_sock", None)

    chunks: list[bytes] = []
    bytes_read = 0
    chunk_size = 65536

    try:
        while bytes_read < content_length:
            now = time.monotonic()
            remaining = deadline - now
            if remaining <= 0:
                return None, ErrorEnvelope(
                    error=f"Request body read exceeded absolute deadline of {timeout_s:.3f}s",
                    code="REQUEST_TIMEOUT",
                    status_code=408,
                )

            if sock is not None:
                try:
                    sock.settimeout(max(0.001, remaining))
                except Exception:
                    pass

            to_read = min(chunk_size, content_length - bytes_read)

            # Use read1 when available to perform at most one underlying socket read,
            # preventing BufferedReader from blocking indefinitely until all to_read bytes arrive.
            if hasattr(rfile, "read1"):
                chunk = rfile.read1(to_read)
            else:
                chunk = rfile.read(to_read)

            if time.monotonic() >= deadline:
                return None, ErrorEnvelope(
                    error=f"Request body read exceeded absolute deadline of {timeout_s:.3f}s",
                    code="REQUEST_TIMEOUT",
                    status_code=408,
                )

            if not chunk:
                # Partial/truncated body
                return None, ErrorEnvelope(
                    error=f"Request body truncated by client: expected {content_length} bytes, received {bytes_read}",
                    code="BODY_TRUNCATED",
                    status_code=400,
                )

            chunks.append(chunk)
            bytes_read += len(chunk)

    except (TimeoutError, OSError) as exc:
        if "timed out" in str(exc).lower():
            return None, ErrorEnvelope(
                error=f"Request body read timed out: {exc}",
                code="REQUEST_TIMEOUT",
                status_code=408,
            )
        return None, ErrorEnvelope(
            error=f"Failed reading request body: {exc}",
            code="BODY_READ_ERROR",
            status_code=400,
        )
    except Exception as exc:
        return None, ErrorEnvelope(
            error=f"Failed reading request body: {exc}",
            code="BODY_READ_ERROR",
            status_code=400,
        )

    body = b"".join(chunks)
    if len(body) != content_length:
        return None, ErrorEnvelope(
            error="Truncated request body: Content-Length mismatch",
            code="TRUNCATED_BODY",
            status_code=400,
        )

    return body, None


def parse_multipart_request(
    body: bytes,
    content_type_header: str,
    limits: IngestionLimits,
) -> tuple[ParsedMultipart | None, ErrorEnvelope | None]:
    """
    Parse multipart/form-data body using email.parser.BytesParser without cgi.
    Performs boundary, defects, field count, file count, and per-file size checks.
    """
    if not content_type_header.lower().startswith("multipart/form-data"):
        return None, ErrorEnvelope(
            error="Expected multipart/form-data",
            code="UNSUPPORTED_MEDIA_TYPE",
            status_code=415,
        )

    # Prepend MIME header so BytesParser parses as a multipart message
    mime_headers = f"Content-Type: {content_type_header}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
    full_message = mime_headers + body

    try:
        msg = BytesParser(policy=default_email_policy).parsebytes(full_message)
    except Exception as exc:
        return None, ErrorEnvelope(
            error=f"Malformed multipart payload: {exc}",
            code="MALFORMED_MULTIPART",
            status_code=400,
        )

    if not msg.is_multipart():
        return None, ErrorEnvelope(
            error="Malformed multipart payload: message is not multipart",
            code="MALFORMED_MULTIPART",
            status_code=400,
        )

    # Check for boundary / structure defects
    defects = list(msg.defects)
    for part in msg.walk():
        defects.extend(part.defects)

    critical_defects = [
        type(d).__name__ for d in defects
        if "Boundary" in type(d).__name__ or "Truncated" in type(d).__name__ or "Malformed" in type(d).__name__
    ]
    if critical_defects:
        return None, ErrorEnvelope(
            error=f"Malformed or truncated multipart payload: {', '.join(critical_defects)}",
            code="MALFORMED_MULTIPART",
            status_code=400,
            details=critical_defects,
        )

    fields: dict[str, str] = {}
    files: dict[str, list[UploadedFile]] = {}
    total_parts = 0
    total_files = 0

    for part in msg.iter_parts():
        total_parts += 1
        if total_parts > limits.max_multipart_fields:
            return None, ErrorEnvelope(
                error=f"Too many multipart fields (exceeded limit of {limits.max_multipart_fields})",
                code="TOO_MANY_FIELDS",
                status_code=400,
            )

        name = part.get_param("name", header="content-disposition")
        if not name:
            continue

        raw_filename = part.get_filename()
        if raw_filename is not None:
            # File part
            total_files += 1
            if total_files > limits.max_files_per_job:
                return None, ErrorEnvelope(
                    error=f"Too many uploaded files (exceeded limit of {limits.max_files_per_job})",
                    code="TOO_MANY_FILES",
                    status_code=400,
                )

            safe_name = sanitize_filename(raw_filename)
            if not validate_upload_extension(safe_name):
                ext = os.path.splitext(safe_name)[1].lower()
                return None, ErrorEnvelope(
                    error=f"Unsupported file extension '{ext}' for {safe_name}. Allowed: {', '.join(sorted(config.ALLOWED_UPLOAD_EXTENSIONS))}",
                    code="UNSUPPORTED_FILE_TYPE",
                    status_code=400,
                )
            payload = part.get_payload(decode=True) or b""

            if len(payload) > limits.max_file_bytes:
                return None, ErrorEnvelope(
                    error=f"File {safe_name} exceeds maximum size ({limits.max_file_bytes // (1024 * 1024)} MB)",
                    code="PAYLOAD_TOO_LARGE",
                    status_code=413,
                )

            up_file = UploadedFile(
                field_name=name,
                filename=raw_filename,
                safe_name=safe_name,
                content=payload,
                content_type=part.get_content_type(),
                size_bytes=len(payload),
            )
            files.setdefault(name, []).append(up_file)
        else:
            # Normal text field
            if name in fields:
                return None, ErrorEnvelope(
                    error="Each option must be supplied as a single text field",
                    code="DUPLICATE_FIELD",
                    status_code=400,
                )
            try:
                text_val = part.get_content()
                if not isinstance(text_val, str):
                    raw_b = part.get_payload(decode=True) or b""
                    text_val = raw_b.decode("utf-8", errors="replace")
            except Exception:
                raw_b = part.get_payload(decode=True) or b""
                text_val = raw_b.decode("utf-8", errors="replace")

            fields[name] = text_val

    return ParsedMultipart(fields=fields, files=files, bytes_read=len(body)), None


MAX_JSON_NESTING = 64


def _json_nesting_exceeds_limit(body: bytes) -> bool:
    depth = 0
    quoted = False
    escaped = False
    for token in body:
        if quoted:
            if escaped:
                escaped = False
            elif token == 92:
                escaped = True
            elif token == 34:
                quoted = False
        elif token == 34:
            quoted = True
        elif token in (91, 123):
            depth += 1
            if depth > MAX_JSON_NESTING:
                return True
        elif token in (93, 125):
            depth -= 1
    return False


def parse_json_request(
    rfile: Any,
    headers: Any,
    max_bytes: int = 2 * 1024 * 1024,
    timeout_s: float = 30.0,
) -> tuple[dict[str, Any] | None, ErrorEnvelope | None]:
    """Read and decode UTF-8 JSON request body safely with timeout (Finding 8)."""
    content_length, err = check_content_length(headers, max_bytes)
    if err:
        return None, err

    assert content_length is not None
    body, err = read_request_body(rfile, content_length, max_bytes, timeout_s=timeout_s)
    if err:
        return None, err

    assert body is not None
    if _json_nesting_exceeds_limit(body):
        return None, ErrorEnvelope(
            error=f"JSON nesting exceeds the limit of {MAX_JSON_NESTING}",
            code="INVALID_JSON",
            status_code=400,
        )
    try:
        def unique_object(pairs):
            decoded = {}
            for key, value in pairs:
                if key in decoded:
                    raise ValueError("Duplicate JSON field")
                decoded[key] = value
            return decoded
        data = json.loads(body.decode("utf-8"), object_pairs_hook=unique_object)
    except (UnicodeDecodeError, ValueError, RecursionError):
        return None, ErrorEnvelope(
            error="Expected a UTF-8 JSON object",
            code="INVALID_JSON",
            status_code=400,
        )

    if not isinstance(data, dict):
        return None, ErrorEnvelope(
            error="Expected a JSON object",
            code="INVALID_JSON",
            status_code=400,
        )

    return data, None


# ── Response Helpers ──────────────────────────────────────────────────────────

def get_allowed_origin(request_origin: str | None, host: str | None) -> str | None:
    """Other localhost applications are separate origins, including their ports."""
    return request_origin if request_origin and host and request_origin == "http://" + host else None


def send_json_response(
    handler: BaseHTTPRequestHandler,
    status_code: int,
    data: dict[str, Any],
    extra_headers: dict[str, str] | None = None,
) -> None:
    """Send JSON response with security and CORS headers."""
    body = json.dumps(data).encode("utf-8")
    handler.send_response(status_code)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))

    req_origin = handler.headers.get("Origin")
    allowed = get_allowed_origin(req_origin, handler.headers.get("Host"))
    if allowed:
        handler.send_header("Access-Control-Allow-Origin", allowed)
    handler.send_header("Vary", "Origin")

    if extra_headers:
        for k, v in extra_headers.items():
            handler.send_header(k, v)

    handler.end_headers()
    handler.wfile.write(body)


def send_error_response(
    handler: BaseHTTPRequestHandler,
    error: ErrorEnvelope,
    extra_headers: dict[str, str] | None = None,
) -> None:
    """Send standardized error response."""
    send_json_response(handler, error.status_code, error.to_dict(), extra_headers=extra_headers)
