"""Explicit live provider checks using generated synthetic CV and image inputs only."""

import argparse
import contextlib
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import re
import sys
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SYNTHETIC_CV = """# Avery Example
avery@example.test | +1 202-555-0100
PROFESSIONAL SUMMARY
Data analyst maintaining Python reporting tools.
PROFESSIONAL EXPERIENCE
DATA ANALYST
Organization: Example Works | Period: 2020-2024
- Reduced report preparation time by 10%.
- Maintained Python reporting tools and documented their installation, tests, and support procedures.
EDUCATION
Bachelor of Science, Example University, 2019
SKILLS
Python, SQL
"""
SYNTHETIC_JD = "Data analyst required with Python and SQL reporting experience. " * 12


def synthetic_image(path):
    from PIL import Image, ImageDraw, ImageFont
    canvas = Image.new("RGB", (900, 420), "white")
    font = ImageFont.load_default(size=34)
    ImageDraw.Draw(canvas).multiline_text((35, 35), "SYNTHETIC TEST DOCUMENT\nReference: TEST-4821\nPython\nSQL\nGraduation: 2025", fill="black", font=font, spacing=18)
    canvas.save(path)


def vision_check(cfg, folder):
    from cv_engine.budget import JobBudget
    from cv_engine.diagnostics import format_safe_error
    from cv_engine.ocr import _OCR_DISPATCH
    path = folder / "synthetic-vision.png"
    synthetic_image(path)
    began = time.monotonic()
    try:
        with JobBudget(overall_timeout=cfg.overall_timeout, max_retries=1, max_ocr_calls=1) as budget:
            budget.record_ocr_call()
            text = _OCR_DISPATCH[cfg.llm_provider](path, cfg=cfg)
            budget.check_deadline("live vision result")
        normalized = re.sub(r"[^A-Z0-9]", "", text.upper())
        passed = all(marker in normalized for marker in ("TEST4821", "PYTHON", "SQL"))
        return {"status": "passed" if passed else "unexpected_output", "seconds": round(time.monotonic()-began, 3), "recognized_markers": passed}
    except Exception as error:
        return {"status": "failed", "seconds": round(time.monotonic()-began, 3), "error": format_safe_error(error, provider=cfg.llm_provider, secrets=(cfg.get_provider_key(),))}


def complete_job(cfg, folder, job):
    from cv_engine.artifacts import get_artifact_file
    from cv_engine.service import JobService
    service = JobService(folder, cfg)
    service.start(restore=False)
    service.jobs[job.job_id] = job
    corrected = False
    try:
        if job.status in {"blocked_hallucination", "blocked_structure"}:
            response, status = service.reformat_job(job, SYNTHETIC_CV)
            if status != 200:
                raise RuntimeError("Synthetic source-backed correction failed: " + response.get("error", "unknown error"))
            corrected = True
        if job.status in {"completed", "partial_success"} and job.roadmap_status != "available":
            service.retry_roadmap(job, job.artifact_revision)
            deadline = time.monotonic() + cfg.overall_timeout + 5
            while getattr(job, "active_operation_token", None) and time.monotonic() < deadline:
                time.sleep(.1)
        formats = ["cv_tailored.docx"] + (["cv_tailored.pdf"] if job.options["generate_pdf"] else [])
        artifacts = {}
        for name in formats:
            path, _, permitted = get_artifact_file(job.job_dir / "output", name)
            artifacts[name] = bool(path and permitted and path.is_file())
        passed = job.status == "completed" and job.verification_passed and job.roadmap_status == "available" and all(artifacts.values())
        return {"status": "passed" if passed else "failed", "source_backed_draft_correction": corrected,
                "artifact_revision": job.artifact_revision, "artifacts": artifacts}
    finally:
        service.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Permit bounded real provider requests with generated synthetic data")
    parser.add_argument("--skip-vision", action="store_true", help="Check CV generation only")
    parser.add_argument("--complete", action="store_true", help="Verify delivery and roadmap; resolve a blocked synthetic draft with its original source")
    parser.add_argument("--pdf", action="store_true", help="Include the configured PDF converter in complete delivery checks")
    parser.add_argument("--timeout", type=float, default=120, help="Deadline per check (maximum 180 seconds)")
    arguments = parser.parse_args()
    if not arguments.live:
        parser.error("Live checks require --live; no provider request was made.")
    if arguments.pdf and not arguments.complete:
        parser.error("--pdf requires --complete")
    if not 0 < arguments.timeout <= 180:
        parser.error("Timeout must be positive and at most 180 seconds.")
    from cv_engine import config
    from cv_engine.diagnostics import sanitize_diagnostic_message
    from cv_engine.pipeline import JobState, run_pipeline
    cfg = replace(config.EngineConfig.from_env(), max_retries=1, max_refinements=0, overall_timeout=arguments.timeout)
    config.validate_config(cfg)
    config.validate_runtime_settings(cfg)
    os.environ["CV_ENGINE_MAX_RETRIES"] = "1"
    os.environ["CV_ENGINE_MAX_REFINEMENTS"] = "0"
    os.environ["CV_ENGINE_OVERALL_TIMEOUT"] = str(arguments.timeout)
    root = Path(__file__).resolve().parents[1]
    folder = root / ".qa" / "live-provider" / uuid.uuid4().hex
    folder.mkdir(parents=True)
    job_dir = folder / "synthetic-job"
    job_dir.mkdir()
    (job_dir / "old_cv.txt").write_text(SYNTHETIC_CV, encoding="utf-8")
    (job_dir / "job_description.txt").write_text(SYNTHETIC_JD, encoding="utf-8")
    job = JobState("synthetic-job", job_dir)
    options = {"provider": cfg.llm_provider, "model": cfg.get_rewrite_model(), "skip_research": True,
               "generate_pdf": arguments.pdf, "max_retries": 1, "overall_timeout": arguments.timeout}
    job.options = options
    began = time.monotonic()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        run_pipeline(job, options)
        completion = complete_job(cfg, folder, job) if arguments.complete else {"status": "skipped"}
        vision = {"status": "skipped"} if arguments.skip_vision else vision_check(cfg, folder)
    successful_response = job.status in {"completed", "partial_success", "blocked_hallucination", "blocked_structure"}
    report = {"provider": cfg.effective_config(), "pipeline_status": job.status, "provider_response_received": successful_response,
              "verification_passed": job.verification_passed, "claim_count": len(job.claims), "roadmap_status": job.roadmap_status,
              "error": job.error_message, "vision": vision, "completion": completion, "elapsed_seconds": round(time.monotonic()-began, 3),
              "synthetic_only": True, "maximum_logical_calls": 2 if arguments.skip_vision else 3}
    encoded = sanitize_diagnostic_message(json.dumps(report, indent=2), secrets=(cfg.get_provider_key(),))
    (folder / "report.json").write_text(encoded, encoding="utf-8")
    print(encoded)
    print("Synthetic evidence directory: " + str(folder))
    if not successful_response or vision["status"] not in {"passed", "skipped"} or completion["status"] not in {"passed", "skipped"}:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
