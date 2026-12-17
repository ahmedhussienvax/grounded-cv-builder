"""CLI entry point for the shared CV processing pipeline."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from . import config


def run(
    drop_folder: str,
    skip_research: bool = False,
    no_pdf: bool = False,
    provider: str | None = None,
    cv_file: str | None = None,
    model: str | None = None,
    settings: dict | None = None,
) -> int:
    """Run the same stateful pipeline used by the web dashboard synchronously."""
    from .pipeline import JobState, run_pipeline

    folder = Path(drop_folder).resolve()
    if not folder.is_dir():
        print(f"[ERR] Drop folder does not exist: {folder}")
        return 1
    active_provider = provider or config.EngineConfig.from_env().llm_provider
    options = {
        "provider": active_provider,
        "tone": config.EngineConfig.from_env().cv_tone,
        "base_url": "",
        "model": model or "",
        "skip_research": skip_research,
        "strict_verifier": True,
        "generate_pdf": not no_pdf,
        "cv_file": cv_file,
    }
    options.update(settings or {})
    job = JobState(f"cli-{int(time.time() * 1000)}", folder)
    job.options = options
    run_pipeline(job, options)
    if job.status in {"completed", "partial_success"}:
        if job.status == "partial_success":
            print("[WARN] Verified CV delivered; roadmap unavailable. Retry it in the dashboard.")
        return 0
    if job.status == "needs_info":
        print(f"[WARN] Questionnaire generated at {folder / 'output' / 'QUESTIONNAIRE.md'}")
        return 2
    if job.status == "blocked_hallucination":
        print(f"[WARN] Draft blocked; inspect {folder / 'output' / 'verification_report.md'}")
        return 3
    if job.status == "blocked_structure":
        print(f"[WARN] Draft blocked due to structural issues; inspect draft at {folder / 'output' / 'draft_cv.md'}")
        return 4
    print(f"[ERR] {job.error_message or 'Pipeline failed.'}")
    return 1


def main() -> None:
    parser = argparse.ArgumentParser(description="CV Engine — grounded CV drafting pipeline")
    parser.add_argument("drop_folder", nargs="?", help="Path to the client drop folder")
    parser.add_argument("--ui", "--serve", action="store_true", help="Start the interactive dashboard")
    parser.add_argument("--port", type=int, default=os.getenv("CV_ENGINE_PORT", "5000"), help="Dashboard port (default: CV_ENGINE_PORT or 5000)")
    parser.add_argument("--host", default="127.0.0.1", help="Dashboard bind host")
    parser.add_argument("--provider", "-p", choices=["openai", "gemini", "claude", "ollama", "custom", "agentrouter", "openrouter"], help="LLM provider")
    parser.add_argument("--model", "-m", default=None, help="Provider model ID; choose an accessible model from that provider")
    parser.add_argument("--cv", dest="cv_file", default=None, help="Explicit path to candidate CV file when multiple CV files exist")
    parser.add_argument("--skip-research", action="store_true", help="Skip web research")
    parser.add_argument("--no-pdf", action="store_true", help="Skip optional PDF conversion")
    parser.add_argument("--doctor", action="store_true", help="Check configuration and dependencies without provider requests")
    parser.add_argument("--language", choices=["en", "ar", "mixed"], default=None, help="Output language; factual names and titles remain in their source language")
    parser.add_argument("--direction", choices=["auto", "ltr", "rtl"], default=None, help="Document writing direction")
    parser.add_argument("--pages", type=int, choices=[1, 2, 3], default=None, help="Advisory page target")
    parser.add_argument("--max-words", type=int, default=None, help="Word budget (100–5000)")
    parser.add_argument("--no-browser", action="store_true", help="Run the dashboard without opening a browser")
    args = parser.parse_args()
    if args.doctor:
        from .doctor import doctor_report
        try:
            report = doctor_report()
        except ValueError as exc:
            print(json.dumps({"status": "invalid_configuration", "error": str(exc)}))
            sys.exit(1)
        print(json.dumps(report, indent=2))
        sys.exit(0 if report["status"] == "ready" else 1)
    if args.ui or args.drop_folder is None:
        from .server import start_server
        from .state import SharedStorageLockError
        if not 0 <= args.port <= 65535:
            parser.error("--port must be between 0 and 65535")
        try:
            start_server(host=args.host, port=args.port, open_browser=not args.no_browser)
        except (OSError, ValueError, SharedStorageLockError) as exc:
            print(f"[ERR] {exc}", file=sys.stderr)
            sys.exit(1)
        return

    provider = args.provider
    model = args.model
    if model and model.lower() in ("openai", "gemini", "claude", "ollama", "custom", "agentrouter", "openrouter") and not provider:
        print(
            f"[DEPRECATION] Passing provider name '{model}' to --model is deprecated. Use --provider {model} instead.",
            file=sys.stderr,
        )
        provider = model.lower()
        model = None

    settings = {key: value for key, value in {"output_language": args.language, "direction": args.direction, "target_pages": args.pages, "max_cv_words": args.max_words}.items() if value is not None}
    if settings:
        sys.exit(run(args.drop_folder, args.skip_research, args.no_pdf, provider, args.cv_file, model, settings))
    sys.exit(run(args.drop_folder, args.skip_research, args.no_pdf, provider, args.cv_file, model))


if __name__ == "__main__":
    main()
