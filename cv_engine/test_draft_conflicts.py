"""Stale browser edits cannot replace a newer verified CV revision."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from unittest.mock import patch

from ._test_storage import configure_test_storage

configure_test_storage()

from .config import EngineConfig
from .pipeline import JobState, run_pipeline
from .server import create_server
from .service import JobService

SOURCE = """# Maya Noor
maya@example.test | +201012345678
EDUCATION
Bachelor of Science, Example University, 2025
SKILLS
Python, SQL
PROJECTS
- Built a Python application and documented installation, tests and support procedures for the team.
"""


class TestDraftConflicts(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="cv_draft_conflict_")
        self.addCleanup(temporary.cleanup)
        self.service = JobService(Path(temporary.name), EngineConfig(llm_provider="ollama"))
        self.httpd = create_server(port=0, service=self.service)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.service.stop)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        folder = self.service.jobs_dir / "draft"
        folder.mkdir()
        (folder / "old_cv.txt").write_text(SOURCE, encoding="utf-8")
        (folder / "job_description.txt").write_text("Python and SQL required for software development. " * 15, encoding="utf-8")
        self.job = JobState("draft", folder)
        self.job.options = {"provider": "ollama", "skip_research": True, "generate_pdf": False}
        with patch("cv_engine.rewriter._call_llm", side_effect=[SOURCE, "# Roadmap\nConfirm requirements."]), contextlib.redirect_stdout(io.StringIO()):
            run_pipeline(self.job, self.job.options)
        self.assertEqual(self.job.status, "completed", self.job.error_message)
        self.service.jobs[self.job.job_id] = self.job

    def version(self):
        with urllib.request.urlopen(self.url + "/api/results?job_id=draft") as response:
            results = json.load(response)
        return {key: results[key] for key in ("artifact_revision", "source_revision", "draft_revision")}

    def save(self, markdown, version):
        payload = {"job_id": "draft", "markdown": markdown, "expected_version": version}
        request = urllib.request.Request(self.url + "/api/reformat", data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json", "X-CV-Engine-Token": self.service.browser_token})
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return response.status, json.load(response)
        except urllib.error.HTTPError as response:
            with response:
                return response.code, json.load(response)

    def test_two_tabs_cannot_overwrite_the_newer_draft_with_a_stale_save(self):
        original_version = self.version()
        updated = SOURCE.replace("Python, SQL", "SQL, Python")
        status, response = self.save(updated, original_version)
        self.assertEqual(status, 200, response)
        latest_version = self.version()
        manifest = (self.job.job_dir / "output/manifest.json").read_bytes()
        status, response = self.save(SOURCE, original_version)
        self.assertEqual((status, response.get("code")), (409, "REVISION_CONFLICT"))
        self.assertEqual(self.version(), latest_version)
        self.assertEqual((self.job.job_dir / "output/manifest.json").read_bytes(), manifest)
        self.assertEqual(self.job.cv_markdown, updated)
        self.assertTrue(self.job.verification_passed)
        status, response = self.save(SOURCE, latest_version)
        self.assertEqual(status, 200, response)

    def test_changed_source_or_draft_and_invalid_version_cannot_mutate_authority(self):
        version = self.version()
        manifest = (self.job.job_dir / "output/manifest.json").read_bytes()
        cases = [(None, 400), ({**version, "artifact_revision": True}, 400),
                 ({**version, "source_revision": "changed"}, 409),
                 ({**version, "draft_revision": "changed"}, 409)]
        for expected, status in cases:
            with self.subTest(version=expected):
                actual, response = self.save(SOURCE, expected)
                self.assertEqual(actual, status, response)
                self.assertEqual((self.job.job_dir / "output/manifest.json").read_bytes(), manifest)
