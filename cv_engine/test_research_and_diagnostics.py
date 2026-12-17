"""Synthetic bounded-network and redaction regressions; no live requests."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ._test_storage import configure_test_storage

configure_test_storage()

from .config import EngineConfig
from .diagnostics import job_diagnostics, log_message
from .researcher import search_company
from .state import JobState


class PageResponse:
    status_code = 200
    headers = {"Content-Type": "text/html; charset=utf-8"}
    encoding = "utf-8"

    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def raise_for_status(self):
        return None

    def iter_content(self, size):
        yield self.body.encode("utf-8")


class TestResearchAndDiagnostics(unittest.TestCase):
    def test_unconfigured_research_is_complete_without_network_or_candidate_queries(self):
        with patch("requests.get", side_effect=AssertionError("Unexpected network access")):
            context = search_company("Company: Acme\nPython required", cfg=EngineConfig())
        self.assertEqual(context.status, "unavailable")
        self.assertEqual(context.sources, [])

    def test_only_matching_configured_company_page_is_attributed_and_bounded(self):
        cfg = EngineConfig(research_company_url="https://acme.example/about", research_max_bytes=512)
        for title, status in (("Acme", "available"), ("Unrelated Company", "unavailable")):
            with self.subTest(title=title), patch("requests.get", return_value=PageResponse(f"<title>{title}</title><h1>{title}</h1><p>Public company information</p>")):
                context = search_company("Company: Acme\nDo not search for Candidate Private Name", cfg=cfg)
                self.assertEqual(context.status, status)
                if status == "available":
                    self.assertEqual(context.sources[0]["url"], cfg.research_company_url)
                    self.assertTrue(context.sources[0]["untrusted"])
                    self.assertNotIn("Candidate Private Name", context.summary())
        with patch("requests.get", return_value=PageResponse("<title>Acme</title>" + "x" * 1000)):
            self.assertEqual(search_company("Company: Acme", cfg=cfg).status, "unavailable")

    def test_secrets_response_bodies_and_url_credentials_are_scrubbed_before_all_job_sinks(self):
        with tempfile.TemporaryDirectory() as directory:
            job = JobState("test", Path(directory))
            job._secrets = ("registered-key",)
            captured = io.StringIO()
            with contextlib.redirect_stdout(captured), job_diagnostics(job):
                log_message("registered-key Authorization=abcdefghijk https://user:password@example.test/?token=query-secret response='Private candidate text'")
            persisted = (Path(directory) / "job_state.json").read_text(encoding="utf-8")
            for secret in ("registered-key", "abcdefghijk", "password", "query-secret", "Private candidate text"):
                self.assertNotIn(secret, captured.getvalue())
                self.assertNotIn(secret, persisted)
            with contextlib.redirect_stdout(io.StringIO()):
                for number in range(210):
                    job.log(f"Phase event {number}")
            self.assertEqual(len(job.logs), 200)
            self.assertEqual(job.log_sequence, 211)
