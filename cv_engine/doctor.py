"""Read-only local configuration and dependency preflight; makes no provider calls."""

from __future__ import annotations

import importlib.util
import platform
import shutil

from . import config
from .diagnostics import sanitize_diagnostic_message
from .pdf_backend import pdf_capabilities


def doctor_report(cfg: config.EngineConfig | None = None) -> dict:
    cfg = cfg or config.EngineConfig.from_env()
    missing = []
    modules = {"python-docx": "docx", "pdfplumber": "pdfplumber", "requests": "requests", "beautifulsoup4": "bs4"}
    dependencies = {name: importlib.util.find_spec(module) is not None for name, module in modules.items()}
    missing.extend(name for name, installed in dependencies.items() if not installed)
    sdk = "anthropic" if cfg.llm_provider == "claude" else "openai" if cfg.llm_provider in {"openai", "custom", "agentrouter", "openrouter"} else None
    if sdk and importlib.util.find_spec(sdk) is None:
        missing.append(f"Install cv-engine[{ 'claude' if sdk == 'anthropic' else 'openai' }]")
    if cfg.llm_provider != "ollama" and not cfg.get_provider_key():
        missing.append("Set the selected provider's API key, or enter it in the dashboard.")
    if not cfg.get_rewrite_model():
        missing.append("Choose an accessible model ID; provider model availability was not queried.")
    try:
        config.validate_runtime_settings(cfg)
    except ValueError as exc:
        missing.append(str(exc))
    effective = cfg.effective_config()
    effective["base_url"] = sanitize_diagnostic_message(effective["base_url"])
    return {
        "status": "ready" if not missing else "needs_configuration", "python": platform.python_version(),
        "mode": cfg.access_mode, "provider": effective, "dependencies": dependencies,
        "missing": missing, "pdf": pdf_capabilities(cfg.pdf_backend),
        "tesseract": {"binary": bool(shutil.which("tesseract")), "python_wrapper": importlib.util.find_spec("pytesseract") is not None},
        "retention_days": cfg.retention_days, "paid_calls": 0, "network_checks": "not performed",
    }
