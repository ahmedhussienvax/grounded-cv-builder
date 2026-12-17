"""
cv_engine/config.py
───────────────────
Central configuration & secure environment loader.
Automatically reads from .env, auth.env, or environment variables.
Supports custom OpenAI-compatible providers (AgentRouter, OpenRouter, vLLM, Groq, etc.).
Provides request-scoped, concurrency-safe configuration via contextvars.
"""

from __future__ import annotations

from .diagnostics import log_message, sanitize_diagnostic_message

import contextvars
from dataclasses import dataclass, field
import json
import os
import math
from pathlib import Path

from .limits import IngestionLimits


# ── Automatic .env / auth file loader (Zero-dependency) ───────────────────────

def _load_env_file(file_path: Path) -> bool:
    """Parses a KEY=VALUE or JSON file and loads into os.environ if not already set."""
    if not file_path.exists():
        return False

    try:
        if file_path.suffix.lower() == ".json":
            data = json.loads(file_path.read_text(encoding="utf-8"))
            for k, v in data.items():
                if k not in os.environ and isinstance(v, str):
                    os.environ[k] = v
            return True

        # Standard .env format
        lines = file_path.read_text(encoding="utf-8").splitlines()
        for line in lines:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip("\"'").strip()
            if key and key not in os.environ:
                os.environ[key] = val
        return True
    except (OSError, json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
        log_message(f"[config] Warning: could not parse {file_path}: {exc}")
        return False


def load_auth():
    """Searches standard locations for .env / auth.env / auth.json."""
    search_dirs = [
        Path.cwd(),
        Path(__file__).resolve().parent.parent,
        Path(__file__).resolve().parent,
        Path.home() / ".cv_engine",
        Path.home() / ".config" / "cv_engine",
    ]

    filenames = [".env", "auth.env", "auth.json", "credentials.env", ".env.local"]
    for directory in search_dirs:
        for fname in filenames:
            candidate = directory / fname
            if candidate.exists() and candidate.is_file():
                _load_env_file(candidate)


# Load environment files on module import
load_auth()


# ── Global Static Constants ───────────────────────────────────────────────────

# All providers that validate_config() and _LLM_DISPATCH recognise.
SUPPORTED_PROVIDERS: tuple[str, ...] = (
    "openai", "custom", "agentrouter", "openrouter", "gemini", "claude", "ollama",
)

# Upload security: max size (default 25 MB) and allowed file extensions
def env_number(name: str, default: int | float, minimum: float, maximum: float) -> int | float:
    try:
        number = int(os.getenv(name, str(default))) if type(default) is int else float(os.getenv(name, str(default)))
    except ValueError:
        raise ValueError(f"{name} must be numeric in {minimum}–{maximum}.") from None
    if not math.isfinite(number) or not minimum <= number <= maximum:
        raise ValueError(f"{name} must be in {minimum}–{maximum}.")
    return number


MAX_UPLOAD_BYTES: int = env_number("CV_ENGINE_MAX_UPLOAD_SIZE", 25 * 1024 * 1024, 1, 1024 * 1024 * 1024)

ALLOWED_UPLOAD_EXTENSIONS: frozenset[str] = frozenset({
    ".pdf", ".docx", ".md", ".txt", ".text",
    ".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp",
})

# Validation & Banned Phrases
BANNED_PHRASES: tuple[str, ...] = (
    "lead architect",
    "system architect",
    "devops architect",
    "independent security audit",
    "independent qa audit",
    "zero factual violations",
    "100% delivery",
    "working toward iso",
    "expert-level ai automation",
    "production-grade rag",
    "ai-assisted",
)


# ── Scoped Configuration Dataclass ────────────────────────────────────────────

@dataclass
class ProviderConfig:
    provider: str
    rewrite_model: str
    vision_model: str
    api_key: str = ""
    base_url: str = ""
    connect_timeout: float = 10.0
    read_timeout: float = 120.0
    overall_timeout: float = 180.0
    max_retries: int = 3


@dataclass
class EngineConfig:
    llm_provider: str = "openai"
    openai_api_key: str = ""
    openai_base_url: str = ""
    openai_model: str = ""
    openai_vision_model: str = ""
    custom_api_key: str = ""
    custom_base_url: str = ""
    custom_model: str = ""
    custom_vision_model: str = ""
    gemini_api_key: str = ""
    gemini_model: str = ""
    gemini_vision_model: str = ""
    anthropic_api_key: str = ""
    anthropic_model: str = ""
    anthropic_vision_model: str = ""
    ollama_model: str = "llama3"
    ollama_vision_model: str = "llava"
    ollama_base_url: str = "http://localhost:11434"
    max_cv_words: int = 1200
    cv_tone: str = "professional"
    target_pages: int = 2
    request_timeout: int = 10
    connect_timeout: float = 10.0
    read_timeout: float = 120.0
    overall_timeout: float = 180.0
    max_retries: int = 3
    max_refinements: int = 1
    max_ocr_calls: int = 50
    max_context_chars: int = 100_000
    user_agent: str = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
    limits: IngestionLimits = field(default_factory=IngestionLimits.from_env)
    max_workers: int = 2
    max_admitted_jobs: int = 4
    idempotency_ttl_s: float = 86400.0
    research_company_url: str = ""
    research_max_bytes: int = 262144
    output_language: str = "en"
    direction: str = "auto"
    pdf_backend: str = "auto"
    pdf_timeout_s: float = 45.0
    access_mode: str = "local"
    retention_days: int = 0
    cleanup_interval_s: float = 300.0
    max_loaded_jobs: int = 256

    def get_rewrite_model(self, provider: str | None = None) -> str:
        p = (provider or self.llm_provider).lower()
        if p == "openai":
            return self.openai_model
        elif p in ("custom", "agentrouter", "openrouter"):
            return self.custom_model or self.openai_model
        elif p == "gemini":
            return self.gemini_model
        elif p == "claude":
            return self.anthropic_model
        elif p == "ollama":
            return self.ollama_model
        return self.openai_model

    def get_vision_model(self, provider: str | None = None) -> str:
        p = (provider or self.llm_provider).lower()
        if p == "openai":
            return self.openai_vision_model or self.openai_model
        elif p in ("custom", "agentrouter", "openrouter"):
            return self.custom_vision_model or self.custom_model or self.openai_vision_model or self.openai_model
        elif p == "gemini":
            return self.gemini_vision_model or self.gemini_model
        elif p == "claude":
            return self.anthropic_vision_model or self.anthropic_model
        elif p == "ollama":
            return self.ollama_vision_model or self.ollama_model
        return self.openai_vision_model or "gpt-4o"

    def get_provider_key(self, provider: str | None = None) -> str:
        p = (provider or self.llm_provider).lower()
        if p == "openai":
            return self.openai_api_key or self.custom_api_key
        elif p in ("custom", "agentrouter", "openrouter"):
            return self.custom_api_key or self.openai_api_key
        elif p == "gemini":
            return self.gemini_api_key
        elif p == "claude":
            return self.anthropic_api_key
        return ""

    def get_provider_base_url(self, provider: str | None = None) -> str:
        p = (provider or self.llm_provider).lower()
        if p == "openai":
            return self.openai_base_url
        elif p in ("custom", "agentrouter", "openrouter"):
            return self.custom_base_url or self.openai_base_url
        elif p == "ollama":
            return self.ollama_base_url
        return ""

    def set_model_for_provider(self, model: str, provider: str | None = None) -> None:
        p = (provider or self.llm_provider).lower()
        if p == "openai":
            self.openai_model = model
        elif p in ("custom", "agentrouter", "openrouter"):
            self.custom_model = model
        elif p == "gemini":
            self.gemini_model = model
        elif p == "claude":
            self.anthropic_model = model
        elif p == "ollama":
            self.ollama_model = model

    def effective_config(self) -> dict:
        """Safe reporting: exposes provider, model, and non-sensitive options without leaking credentials."""
        base_url = ""
        p = self.llm_provider.lower()
        if p in ("custom", "agentrouter", "openrouter"):
            base_url = self.custom_base_url or self.openai_base_url
        elif p == "openai":
            base_url = self.openai_base_url
        elif p == "ollama":
            base_url = self.ollama_base_url

        return {
            "provider": self.llm_provider,
            "rewrite_model": self.get_rewrite_model(),
            "vision_model": self.get_vision_model(),
            "base_url": sanitize_diagnostic_message(base_url, secrets=tuple(key for key in (self.openai_api_key, self.custom_api_key, self.gemini_api_key, self.anthropic_api_key) if key)),
            "tone": self.cv_tone,
            "target_pages": self.target_pages,
            "max_cv_words": self.max_cv_words,
            "connect_timeout": self.connect_timeout,
            "read_timeout": self.read_timeout,
            "overall_timeout": self.overall_timeout,
            "max_retries": self.max_retries,
            "max_refinements": self.max_refinements,
            "max_ocr_calls": self.max_ocr_calls,
            "max_context_chars": self.max_context_chars,
            "output_language": self.output_language, "direction": self.direction,
            "pdf_backend": self.pdf_backend,
        }

    @classmethod
    def from_env(cls) -> EngineConfig:
        provider = os.getenv("CV_ENGINE_LLM_PROVIDER", "openai")
        openai_key = os.getenv("OPENAI_API_KEY", "")
        openai_base = os.getenv("OPENAI_BASE_URL", "")
        openai_mod = os.getenv(
            "OPENAI_MODEL",
            os.getenv("CV_ENGINE_OPENAI_MODEL", ""),
        )
        openai_vis = os.getenv("OPENAI_VISION_MODEL", os.getenv("CV_ENGINE_OPENAI_VISION_MODEL", ""))

        custom_key = os.getenv("CUSTOM_API_KEY", os.getenv("AGENTROUTER_API_KEY", os.getenv("OPENROUTER_API_KEY", "")))
        custom_base = os.getenv("CUSTOM_BASE_URL", os.getenv("AGENTROUTER_BASE_URL", os.getenv("OPENROUTER_BASE_URL", "")))
        custom_mod = os.getenv("CUSTOM_MODEL", os.getenv("AGENTROUTER_MODEL", os.getenv("OPENROUTER_MODEL", "")))
        custom_vis = os.getenv("CUSTOM_VISION_MODEL", os.getenv("CV_ENGINE_CUSTOM_VISION_MODEL", ""))
        gemini_vis = os.getenv("GEMINI_VISION_MODEL", os.getenv("CV_ENGINE_GEMINI_VISION_MODEL", ""))
        anthropic_vis = os.getenv("ANTHROPIC_VISION_MODEL", os.getenv("CV_ENGINE_ANTHROPIC_VISION_MODEL", ""))
        ollama_vis = os.getenv("CV_ENGINE_OLLAMA_VISION_MODEL", "llava")

        conn_t = env_number("CV_ENGINE_CONNECT_TIMEOUT", 10.0, .001, 3600)
        read_t = env_number("CV_ENGINE_READ_TIMEOUT", 120.0, .001, 3600)
        over_t = env_number("CV_ENGINE_OVERALL_TIMEOUT", 180.0, .001, 3600)
        max_ret = env_number("CV_ENGINE_MAX_RETRIES", 3, 0, 10)
        max_ref = env_number("CV_ENGINE_MAX_REFINEMENTS", 1, 0, 3)
        max_ocr = env_number("CV_ENGINE_MAX_OCR_CALLS", 50, 0, 100)
        max_ctx = env_number("CV_ENGINE_MAX_CONTEXT_CHARS", 100000, 1, 1000000)
        max_work = env_number("CV_ENGINE_MAX_WORKERS", 2, 1, 8)
        max_adm = env_number("CV_ENGINE_MAX_ADMITTED_JOBS", 4, max_work, 32)

        return cls(
            llm_provider=provider,
            openai_api_key=openai_key,
            openai_base_url=openai_base,
            openai_model=openai_mod,
            openai_vision_model=openai_vis,
            custom_api_key=custom_key,
            custom_base_url=custom_base,
            custom_model=custom_mod,
            custom_vision_model=custom_vis,
            gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
            gemini_model=os.getenv("GEMINI_MODEL", os.getenv("CV_ENGINE_GEMINI_MODEL", "")),
            gemini_vision_model=gemini_vis,
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", ""),
            anthropic_model=os.getenv(
                "ANTHROPIC_MODEL",
                os.getenv("CV_ENGINE_ANTHROPIC_MODEL", ""),
            ),
            anthropic_vision_model=anthropic_vis,
            ollama_model=os.getenv("OLLAMA_MODEL", os.getenv("CV_ENGINE_OLLAMA_MODEL", "llama3")),
            ollama_vision_model=ollama_vis,
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", os.getenv("CV_ENGINE_OLLAMA_URL", "http://localhost:11434")),
            max_cv_words=env_number("CV_ENGINE_MAX_WORDS", 1200, 100, 5000),
            cv_tone=os.getenv("CV_ENGINE_TONE", "professional"),
            target_pages=env_number("CV_ENGINE_PAGES", 2, 1, 3),
            request_timeout=env_number("CV_ENGINE_REQUEST_TIMEOUT", 10, 1, 60),
            connect_timeout=conn_t,
            read_timeout=read_t,
            overall_timeout=over_t,
            max_retries=max_ret,
            max_refinements=max_ref,
            max_ocr_calls=max_ocr,
            max_context_chars=max_ctx,
            limits=IngestionLimits.from_env(),
            max_workers=max_work,
            max_admitted_jobs=max_adm,
            research_company_url=os.getenv("CV_ENGINE_RESEARCH_COMPANY_URL", ""),
            research_max_bytes=env_number("CV_ENGINE_RESEARCH_MAX_BYTES", 262144, 1, 1048576),
            output_language=os.getenv("CV_ENGINE_OUTPUT_LANGUAGE", "en"),
            direction=os.getenv("CV_ENGINE_DIRECTION", "auto"),
            pdf_backend=os.getenv("CV_ENGINE_PDF_BACKEND", "auto"),
            pdf_timeout_s=env_number("CV_ENGINE_PDF_TIMEOUT", 45.0, .001, 120),
            access_mode=os.getenv("CV_ENGINE_ACCESS_MODE", "local"),
            retention_days=env_number("CV_ENGINE_RETENTION_DAYS", 0, 0, 365),
            cleanup_interval_s=env_number("CV_ENGINE_CLEANUP_INTERVAL", 300.0, 1, 86400),
            max_loaded_jobs=env_number("CV_ENGINE_MAX_LOADED_JOBS", 256, max_adm, 10000),
        )


# ── Concurrency-Safe ContextVar Management ────────────────────────────────────

_current_config: contextvars.ContextVar[EngineConfig | None] = contextvars.ContextVar(
    "current_engine_config", default=None
)


def get_config() -> EngineConfig:
    """Returns the current request/job-scoped configuration, or default from environment."""
    cfg = _current_config.get()
    if cfg is None:
        cfg = EngineConfig.from_env()
        _current_config.set(cfg)
    return cfg


def set_config(cfg: EngineConfig) -> contextvars.Token:
    """Sets the configuration for the current context (thread/task)."""
    return _current_config.set(cfg)


def reset_config(token: contextvars.Token) -> None:
    """Resets the configuration to the previous token state."""
    _current_config.reset(token)


def refresh_env():
    """Reloads environment variables in case .env was updated at runtime."""
    load_auth()


def validate_config(cfg: EngineConfig | None = None) -> None:
    """Raise early if the provider is unknown or has no API key."""
    if cfg is None:
        cfg = get_config()

    p = cfg.llm_provider.lower()
    if p not in SUPPORTED_PROVIDERS:
        raise ValueError(
            f"[cv_engine] Unknown LLM provider: '{cfg.llm_provider}'. "
            f"Supported providers: {', '.join(SUPPORTED_PROVIDERS)}"
        )

    checks = {
        "openai":      cfg.openai_api_key or cfg.custom_api_key,
        "custom":      cfg.custom_api_key or cfg.openai_api_key,
        "agentrouter": cfg.custom_api_key or cfg.openai_api_key,
        "openrouter":  cfg.custom_api_key or cfg.openai_api_key,
        "gemini":      cfg.gemini_api_key,
        "claude":      cfg.anthropic_api_key,
        "ollama":      True,
    }
    key_present = checks.get(p, False)
    if not key_present:
        key_name = {"gemini": "GEMINI_API_KEY", "claude": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}.get(p, "CUSTOM_API_KEY")
        raise EnvironmentError(
            f"[cv_engine] LLM_PROVIDER is '{cfg.llm_provider}' but the "
            f"corresponding API key is not set in your environment or .env file.\n"
            f"Please set {key_name} in your environment or .env file."
        )
    if not cfg.get_rewrite_model():
        raise ValueError("Set the selected provider's model ID in the environment or pass --model / choose Model Name.")


def validate_provider_settings(cfg: EngineConfig | None = None) -> None:
    """Validate provider, model, timeouts, tone, and page settings before expensive pipeline work."""
    if cfg is None:
        cfg = get_config()
    validate_config(cfg)
    validate_layout_settings(cfg)
    if cfg.target_pages <= 0:
        raise ValueError(f"target_pages must be positive, got {cfg.target_pages}")
    if cfg.max_cv_words <= 0:
        raise ValueError(f"max_cv_words must be positive, got {cfg.max_cv_words}")
    if cfg.connect_timeout <= 0 or cfg.read_timeout <= 0 or cfg.overall_timeout <= 0:
        raise ValueError("connect_timeout, read_timeout, and overall_timeout must be positive")
    if cfg.max_retries < 0 or cfg.max_refinements < 0 or cfg.max_ocr_calls < 0:
        raise ValueError("Budget limits cannot be negative")


def validate_layout_settings(cfg: EngineConfig) -> None:
    if cfg.output_language not in {"en", "ar", "mixed"} or cfg.direction not in {"auto", "ltr", "rtl"}:
        raise ValueError("Output language must be en, ar or mixed; direction must be auto, ltr or rtl.")
    if cfg.cv_tone not in {"professional", "modern", "executive"}:
        raise ValueError("Tone must be professional, modern or executive.")
    if not 1 <= cfg.target_pages <= 3 or not 100 <= cfg.max_cv_words <= 5000:
        raise ValueError("Target pages must be 1–3; maximum words must be 100–5000.")
    if cfg.pdf_backend not in {"auto", "libreoffice", "word", "disabled"} or not 0 < cfg.pdf_timeout_s <= 120:
        raise ValueError("PDF backend must be auto, libreoffice, word or disabled; timeout must be 1–120 seconds.")


def apply_output_options(cfg: EngineConfig, options: dict) -> None:
    for name in ("output_language", "direction", "target_pages", "max_cv_words"):
        if name in options:
            setattr(cfg, name, options[name])
    validate_layout_settings(cfg)


def validate_runtime_settings(cfg: EngineConfig) -> None:
    validate_layout_settings(cfg)
    if cfg.llm_provider not in SUPPORTED_PROVIDERS:
        raise ValueError("Select a supported provider.")
    if cfg.access_mode != "local":
        raise ValueError("Only local single-operator access is supported in this release.")
    if not 0 <= cfg.retention_days <= 365 or cfg.cleanup_interval_s <= 0:
        raise ValueError("Retention must be 0–365 days and cleanup interval must be positive.")
    if cfg.max_workers < 1 or cfg.max_admitted_jobs < cfg.max_workers or cfg.max_loaded_jobs < cfg.max_admitted_jobs:
        raise ValueError("Job capacity must accommodate workers; loaded-job capacity must accommodate admitted jobs.")
    for name in ("connect_timeout", "read_timeout", "overall_timeout", "pdf_timeout_s"):
        number = getattr(cfg, name)
        if not math.isfinite(number) or number <= 0:
            raise ValueError(f"{name} must be a finite positive duration.")


# ── Module-level backward compatibility (__getattr__) ─────────────────────────

def __getattr__(name: str):
    """Dynamically route attribute access to the current request-scoped EngineConfig."""
    cfg = get_config()
    mapping = {
        "LLM_PROVIDER": cfg.llm_provider,
        "OPENAI_API_KEY": cfg.openai_api_key,
        "OPENAI_BASE_URL": cfg.openai_base_url,
        "OPENAI_MODEL": cfg.openai_model,
        "OPENAI_VISION_MODEL": cfg.openai_vision_model,
        "CUSTOM_API_KEY": cfg.custom_api_key,
        "CUSTOM_BASE_URL": cfg.custom_base_url,
        "CUSTOM_MODEL": cfg.custom_model,
        "CUSTOM_VISION_MODEL": cfg.custom_vision_model,
        "GEMINI_API_KEY": cfg.gemini_api_key,
        "GEMINI_MODEL": cfg.gemini_model,
        "GEMINI_VISION_MODEL": cfg.gemini_vision_model,
        "ANTHROPIC_API_KEY": cfg.anthropic_api_key,
        "ANTHROPIC_MODEL": cfg.anthropic_model,
        "ANTHROPIC_VISION_MODEL": cfg.anthropic_vision_model,
        "OLLAMA_MODEL": cfg.ollama_model,
        "OLLAMA_VISION_MODEL": cfg.ollama_vision_model,
        "OLLAMA_BASE_URL": cfg.ollama_base_url,
        "MAX_CV_WORDS": cfg.max_cv_words,
        "CV_TONE": cfg.cv_tone,
        "TARGET_PAGES": cfg.target_pages,
        "REQUEST_TIMEOUT": cfg.request_timeout,
        "CONNECT_TIMEOUT": cfg.connect_timeout,
        "READ_TIMEOUT": cfg.read_timeout,
        "OVERALL_TIMEOUT": cfg.overall_timeout,
        "MAX_RETRIES": cfg.max_retries,
        "MAX_REFINEMENTS": cfg.max_refinements,
        "MAX_OCR_CALLS": cfg.max_ocr_calls,
        "MAX_CONTEXT_CHARS": cfg.max_context_chars,
        "USER_AGENT": cfg.user_agent,
    }
    if name in mapping:
        return mapping[name]
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
