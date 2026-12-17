"""cv_engine/diagnostics.py
───────────────────────
Diagnostic protection, safe error classification, and secret redaction (G23 / Finding 8).
Ensures provider exceptions, response bodies, tokens, and candidate text are not leaked
to stdout, stderr, logs, telemetry, or HTTP responses.
"""

from __future__ import annotations

import contextvars
import json
import re
import time
from contextlib import contextmanager
from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode


_SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_\-]{15,}", re.IGNORECASE),
    re.compile(r"AIza[0-9A-Za-z\-_]{30,}", re.IGNORECASE),
    re.compile(r"Bearer\s+[A-Za-z0-9_\-\.]{15,}", re.IGNORECASE),
    re.compile(r"x-goog-api-key:\s*[^\s,]+", re.IGNORECASE),
    re.compile(r"(?:api[-_]?key|secret|token|password|auth|authorization)\s*[:=]\s*['\"]?([A-Za-z0-9_\-\.]{8,})['\"]?", re.IGNORECASE),
]

_RESPONSE_BODY_LEAK_PATTERNS = [
    re.compile(r"(?:body|response|content|data)\s*[:=]\s*['\"].*?['\"]", re.IGNORECASE | re.DOTALL),
    re.compile(r"\{['\"]error['\"]\s*:\s*\{.*?\}\}", re.IGNORECASE | re.DOTALL),
]

_diagnostic_sink = contextvars.ContextVar("diagnostic_sink", default=None)


@contextmanager
def job_diagnostics(job):
    token = _diagnostic_sink.set(job.log)
    try:
        yield
    finally:
        _diagnostic_sink.reset(token)


def _redact_url(match: re.Match) -> str:
    parsed = urlsplit(match.group())
    query = [(key, "[REDACTED]" if re.search(r"key|token|secret|pass|auth|signature", key, re.I) else val)
             for key, val in parse_qsl(parsed.query, keep_blank_values=True)]
    host = parsed.netloc.rsplit("@", 1)[-1]
    return urlunsplit((parsed.scheme, host, parsed.path, urlencode(query), ""))


def log_message(message: str, component: str = "engine", code: str = "INFO") -> None:
    safe = sanitize_diagnostic_message(message)
    sink = _diagnostic_sink.get()
    if sink:
        sink(safe)
    else:
        print(json.dumps({"time": time.time(), "component": component, "code": code, "message": safe}))


def sanitize_diagnostic_message(msg: str, secrets: tuple[str, ...] = ()) -> str:
    """Scrub known credentials, regex credential patterns, and raw provider dumps."""
    if not isinstance(msg, str):
        msg = str(msg)

    # 1. Redact registered secrets
    for secret in secrets:
        if secret and len(secret) >= 3:
            msg = msg.replace(secret, "[REDACTED]")

    # 2. Redact credential patterns
    for pat in _SECRET_PATTERNS:
        msg = pat.sub("[REDACTED]", msg)
    for pat in _RESPONSE_BODY_LEAK_PATTERNS:
        msg = pat.sub("[REDACTED RESPONSE]", msg)
    msg = re.sub(r"https?://[^\s<>]+", _redact_url, msg)
    return msg[:4000]


def classify_error(exc: Exception) -> str:
    """Return a high-level, safe classification name for an exception."""
    status_code = getattr(exc, "status_code", getattr(exc, "code", None))
    if hasattr(exc, "response") and hasattr(exc.response, "status_code"):
        status_code = exc.response.status_code

    if status_code == 401 or "401" in type(exc).__name__:
        return "AuthenticationError (401)"
    if status_code == 403 or "403" in type(exc).__name__:
        return "PermissionDeniedError (403)"
    if status_code == 404 or "404" in type(exc).__name__:
        return "NotFoundError (404)"
    if status_code == 429 or "429" in type(exc).__name__:
        return "RateLimitError (429)"
    if status_code == 400 or status_code == 422:
        return f"InvalidRequestError ({status_code})"
    if status_code in (500, 502, 503, 504):
        return f"ProviderServerError ({status_code})"

    exc_name = type(exc).__name__
    exc_str = str(exc).lower()

    if "unauthorized" in exc_str or "api key" in exc_str:
        return "AuthenticationError (401)"
    if "forbidden" in exc_str or "permission denied" in exc_str:
        return "PermissionDeniedError (403)"
    if "rate limit" in exc_str or "quota" in exc_str:
        return "RateLimitError (429)"
    if "timed out" in exc_str or "timeout" in exc_str:
        return "TimeoutError"
    if "connection" in exc_str:
        return "ConnectionError"
    if "empty" in exc_str and ("cv" in exc_str or "input" in exc_str or "file" in exc_str or "required" in exc_str):
        return "EmptyInputError"

    if isinstance(exc, (TypeError, KeyError, AttributeError, NameError)):
        return type(exc).__name__
    if isinstance(exc, TimeoutError):
        return "TimeoutError"
    if isinstance(exc, ConnectionError):
        return "ConnectionError"
    if isinstance(exc, ValueError):
        return "ValueError"

    return exc_name


def format_safe_error(exc: Exception, provider: str = "", secrets: tuple[str, ...] = ()) -> str:
    """
    Format a safe diagnostic message without printing unrestricted response bodies,
    raw JSON blobs, candidate text, or credentials.
    """
    classification = classify_error(exc)
    prov_prefix = f"[{provider}] " if provider else ""

    # Concise safe descriptions based on classification
    if "AuthenticationError" in classification:
        desc = "Provider rejected credentials; check configured API key."
    elif "PermissionDeniedError" in classification:
        desc = "Access denied by provider for the requested model/resource."
    elif "NotFoundError" in classification:
        desc = "Requested model or endpoint not found."
    elif "RateLimitError" in classification:
        desc = "Rate limit or quota exceeded; request may be retried."
    elif "TimeoutError" in classification:
        desc = "Request or overall execution budget exceeded deadline."
    elif "ConnectionError" in classification:
        desc = "Network connection failed or was reset by peer."
    elif "ProviderServerError" in classification:
        desc = "Provider server encountered an internal error."
    elif "InvalidRequestError" in classification:
        desc = "Provider rejected request format or parameters."
    elif "EmptyInputError" in classification:
        desc = "Required candidate input file is empty or contains no readable text."
    elif "ContextBudget" in classification or isinstance(exc, ValueError) and "ContextBudget" in type(exc).__name__:
        desc = "Prompt context size exceeds configured character budget."
    elif isinstance(exc, ValueError):
        desc = "Invalid value or argument provided."
    elif isinstance(exc, RuntimeError):
        desc = "Runtime processing error encountered."
    elif isinstance(exc, (TypeError, KeyError, AttributeError, NameError)):
        desc = "Internal structured data error."
    elif isinstance(exc, FileNotFoundError):
        desc = "Required file or resource not found."
    else:
        desc = "An unclassified internal or provider error occurred."

    safe_msg = f"{prov_prefix}{classification}: {desc}"
    return sanitize_diagnostic_message(safe_msg, secrets=secrets)
