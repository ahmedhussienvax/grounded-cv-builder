"""The opt-in live checker must retain factual gates and prior synthetic drafts."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ._test_storage import configure_test_storage

configure_test_storage()

from .config import EngineConfig
from .pipeline import JobState, run_pipeline
from tools.check_live_provider import SYNTHETIC_CV, SYNTHETIC_JD, complete_job


class TestLiveAcceptance(unittest.TestCase):
    def test_blocked_model_draft_requires_source_backed_correction_before_delivery(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            folder = root / "synthetic-job"
            folder.mkdir()
            (folder / "old_cv.txt").write_text(SYNTHETIC_CV, encoding="utf-8")
            (folder / "job_description.txt").write_text(SYNTHETIC_JD, encoding="utf-8")
            job = JobState("synthetic-job", folder)
            job.options = {"provider": "ollama", "skip_research": True, "generate_pdf": False}
            cfg = EngineConfig(llm_provider="ollama")
            unsupported = SYNTHETIC_CV.replace("10%", "90%")
            with patch("cv_engine.rewriter._call_llm", side_effect=[unsupported, "# Roadmap\nConfirm requirements before learning."]):
                run_pipeline(job, job.options)
                self.assertEqual(job.status, "blocked_hallucination")
                prior_path = folder / f"output/revisions/rev_{job.artifact_revision}/manifest.json"
                prior_manifest = prior_path.read_bytes()
                outcome = complete_job(cfg, root, job)
            self.assertEqual(outcome["status"], "passed", outcome)
            self.assertTrue(outcome["source_backed_draft_correction"])
            self.assertEqual(job.cv_markdown, SYNTHETIC_CV)
            self.assertTrue(job.verification_passed)
            self.assertEqual(job.roadmap_status, "available")
            self.assertEqual(prior_path.read_bytes(), prior_manifest)
