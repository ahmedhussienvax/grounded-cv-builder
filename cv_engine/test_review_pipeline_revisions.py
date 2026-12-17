"""Regression coverage for revision allocation across fresh CLI pipeline attempts."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from .artifacts import load_manifest, publish_revision
from .pipeline import JobState, run_pipeline


SOURCE = """# Jane Doe
jane@example.test
## Professional Experience
ENGINEER
Organization: Acme Corp | Period: 2020 - 2024
- Managed 7 staff.
## Skills
Python, SQL
"""


class TestPipelinePublishedRevision(unittest.TestCase):
    def test_fresh_attempt_persists_the_allocated_revision_for_every_outcome(self):
        outputs = {
            "completed": SOURCE,
            "blocked_structure": "# Jane Doe",
            "blocked_hallucination": SOURCE.replace("Managed 7", "Managed 70"),
        }
        for expected_status, model_output in outputs.items():
            with self.subTest(status=expected_status), tempfile.TemporaryDirectory() as directory:
                folder = Path(directory)
                (folder / "old_cv.txt").write_text(SOURCE, encoding="utf-8")
                (folder / "job_description.txt").write_text(
                    "Software engineer requiring Python SQL and backend development. " * 12,
                    encoding="utf-8",
                )
                output = folder / "output"
                prior = publish_revision(
                    output, "synthetic-rerun", 1, 1, "prior-source", "prior-draft",
                    False, False, ["Prior attempt"], [], {"draft_cv.md": "Previous draft"},
                )
                prior_bytes = (output / "revisions/rev_1/manifest.json").read_bytes()
                job = JobState("synthetic-rerun", folder)
                options = dict(
                    provider="ollama", tone="professional", base_url="", model="",
                    skip_research=True, generate_pdf=False,
                )
                job.options = options
                with (
                    contextlib.redirect_stdout(io.StringIO()),
                    patch("cv_engine.rewriter._call_llm", return_value=model_output),
                    patch("cv_engine.rewriter.get_last_completion", return_value=None),
                ):
                    run_pipeline(job, options)

                self.assertEqual(job.status, expected_status)
                latest = load_manifest(output)
                self.assertIsNotNone(latest)
                self.assertGreater(latest.artifact_revision, prior.artifact_revision)
                self.assertEqual(job.artifact_revision, latest.artifact_revision)
                saved = json.loads((folder / "job_state.json").read_text(encoding="utf-8"))
                self.assertEqual(saved["artifact_revision"], latest.artifact_revision)
                self.assertEqual((output / "revisions/rev_1/manifest.json").read_bytes(), prior_bytes)


if __name__ == "__main__":
    unittest.main()
