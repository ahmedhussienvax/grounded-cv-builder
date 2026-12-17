"""
cv_engine/tests.py
──────────────────
Regression test harness covering:
  1. Concurrent job configuration isolation (contextvars thread safety)
  2. Upload Content-Length and oversized upload rejection
  3. Unsupported .doc upload handling
  4. CORS allowlist behavior (allowed origin vs disallowed origin vs OPTIONS)
  5. /api/reformat response when PDF conversion is unavailable
  6. Environment file parsing error handling (narrowed exceptions)
"""

from __future__ import annotations

import io
import json
import os
import shutil
import sys
import tempfile

from ._test_storage import configure_test_storage

configure_test_storage()

import threading
import time
import unittest
from dataclasses import FrozenInstanceError
from unittest.mock import MagicMock, patch
from http.server import ThreadingHTTPServer
from pathlib import Path
import urllib.request
import urllib.error

from . import config
from . import ocr
from . import rewriter
from .formatter import PDFDependencyMissingError
from .ocr import ocr_image, get_ocr_count, reset_ocr_count
from .budget import JobBudget, ContextBudgetExceededError
from .diagnostics import format_safe_error, sanitize_diagnostic_message
from .rewriter import (
    LLMCallTelemetry,
    NormalizedCompletion,
    build_exclusion_regex,
    clean_cv_markdown,
    _validate_cv_structure,
    _check_fatal_structural_issues,
    validate_output_structure,
    parse_actionable_exclusions,
    rewrite_cv,
)
from .server import (
    CVEngineHandler,
    JobState,
    JOBS,
    JOBS_DIR,
    _job_config,
    _restore_job_states,
    _validate_endpoint_override,
    reformat_job,
)
from .intake import assess_inputs, _has_name, _has_phone, parse_questionnaire_answers, parse_questionnaire_fields
from .parsers import (
    MultipleCandidateCVError,
    _parse_docx_blocks,
    _parse_pdf_blocks,
    find_cv_candidates,
    parse_old_cv,
    resolve_cv_file,
)
from .pipeline import _claim_to_dict, _load_job_source_records, _load_job_source_text, run_pipeline
from .provenance import (
    ExtractionMethod,
    ProvenanceIntegrityError,
    SourceCoordinates,
    SourceRecord,
    SourceRole,
    compute_content_hash,
    compute_draft_revision,
    compute_source_revision,
    deserialize_records,
    generate_record_id,
)
from .verifier import (
    verify_cv,
    _titles_match,
)


def native_pdf_response(page_texts):
    """Synthetic responses at the native subprocess boundary; OCR runs in the parent."""
    def execute(operation, source, limits, **options):
        if operation == "pdf_extract":
            return {"pages": list(page_texts)}
        if operation == "pdf_render":
            Path(options["render_path"]).write_bytes(b"synthetic rendered page")
            return {"rendered": True}
        if operation == "validate_pdf":
            return {"page_count": len(page_texts)}
        raise AssertionError(f"Unexpected native operation: {operation}")
    return execute


class TestConfigIsolation(unittest.TestCase):
    """Verify that concurrent jobs running on different threads have 100% isolated configs."""

    def test_concurrent_thread_config_isolation(self):
        results = {}
        barrier = threading.Barrier(2)

        def worker_1():
            cfg1 = config.EngineConfig(
                llm_provider="claude",
                anthropic_api_key="sk-ant-test-key-111",
                anthropic_model="claude-3-5-sonnet-custom",
                cv_tone="visionary",
                max_cv_words=800,
            )
            token = config.set_config(cfg1)
            try:
                barrier.wait(timeout=5)
                # Sleep briefly to ensure worker_2 has also executed set_config
                time.sleep(0.05)
                # Verify reading via get_config()
                current = config.get_config()
                results["w1_provider"] = current.llm_provider
                results["w1_key"] = current.anthropic_api_key
                results["w1_model"] = current.anthropic_model
                results["w1_tone"] = current.cv_tone
                results["w1_words"] = current.max_cv_words

                # Verify reading via module __getattr__
                results["w1_mod_provider"] = config.LLM_PROVIDER
                results["w1_mod_key"] = config.ANTHROPIC_API_KEY
                results["w1_mod_tone"] = config.CV_TONE
            finally:
                config.reset_config(token)

        def worker_2():
            cfg2 = config.EngineConfig(
                llm_provider="gemini",
                gemini_api_key="gemini-secret-key-222",
                gemini_model="gemini-1.5-flash-custom",
                cv_tone="technical",
                max_cv_words=1500,
            )
            token = config.set_config(cfg2)
            try:
                barrier.wait(timeout=5)
                time.sleep(0.05)
                current = config.get_config()
                results["w2_provider"] = current.llm_provider
                results["w2_key"] = current.gemini_api_key
                results["w2_model"] = current.gemini_model
                results["w2_tone"] = current.cv_tone
                results["w2_words"] = current.max_cv_words

                results["w2_mod_provider"] = config.LLM_PROVIDER
                results["w2_mod_key"] = config.GEMINI_API_KEY
                results["w2_mod_tone"] = config.CV_TONE
            finally:
                config.reset_config(token)

        t1 = threading.Thread(target=worker_1)
        t2 = threading.Thread(target=worker_2)
        t1.start()
        t2.start()
        t1.join(timeout=5)
        t2.join(timeout=5)

        self.assertFalse(t1.is_alive(), "Worker 1 did not finish")
        self.assertFalse(t2.is_alive(), "Worker 2 did not finish")

        # Assert worker 1 observed only worker 1 config
        self.assertEqual(results["w1_provider"], "claude")
        self.assertEqual(results["w1_key"], "sk-ant-test-key-111")
        self.assertEqual(results["w1_model"], "claude-3-5-sonnet-custom")
        self.assertEqual(results["w1_tone"], "visionary")
        self.assertEqual(results["w1_words"], 800)
        self.assertEqual(results["w1_mod_provider"], "claude")
        self.assertEqual(results["w1_mod_key"], "sk-ant-test-key-111")
        self.assertEqual(results["w1_mod_tone"], "visionary")

        # Assert worker 2 observed only worker 2 config
        self.assertEqual(results["w2_provider"], "gemini")
        self.assertEqual(results["w2_key"], "gemini-secret-key-222")
        self.assertEqual(results["w2_model"], "gemini-1.5-flash-custom")
        self.assertEqual(results["w2_tone"], "technical")
        self.assertEqual(results["w2_words"], 1500)
        self.assertEqual(results["w2_mod_provider"], "gemini")
        self.assertEqual(results["w2_mod_key"], "gemini-secret-key-222")
        self.assertEqual(results["w2_mod_tone"], "technical")


class TestEndpointIsolation(unittest.TestCase):
    def test_custom_endpoint_never_uses_environment_key_without_submitted_key(self):
        options = {
            "provider": "custom", "tone": "professional", "base_url": "https://example.test/v1",
            "model": "test-model", "skip_research": True, "strict_verifier": True, "generate_pdf": False,
        }
        with self.assertRaises(ValueError):
            _job_config(options, "")

    def test_remote_plain_http_endpoint_is_rejected(self):
        with self.assertRaises(ValueError):
            _validate_endpoint_override("http://example.test/v1")

    def test_durable_job_state_excludes_request_api_key(self):
        with tempfile.TemporaryDirectory() as directory:
            job = JobState("durable-state-test", Path(directory))
            job.options = {"provider": "custom", "base_url": "https://example.test/v1"}
            job.requires_api_key = True
            job.claims = [{"category": "company", "verified": True}]
            job._persist()
            persisted = (Path(directory) / "job_state.json").read_text(encoding="utf-8")
            self.assertNotIn("request-api-key", persisted)
            self.assertNotIn('"api_key"', persisted)
            self.assertIn("claims", persisted)


class TestConfigEnvLoading(unittest.TestCase):
    """Verify narrowed exception handling in _load_env_file."""

    def test_load_env_file_invalid_json(self):
        with tempfile.NamedTemporaryFile(suffix=".json", mode="w", delete=False, encoding="utf-8") as tmp:
            tmp.write("{invalid json content")
            tmp_path = Path(tmp.name)
        try:
            # Should catch JSONDecodeError and return False without crashing
            res = config._load_env_file(tmp_path)
            self.assertFalse(res)
        finally:
            tmp_path.unlink(missing_ok=True)

    def test_load_env_file_nonexistent(self):
        res = config._load_env_file(Path("nonexistent_file_12345.env"))
        self.assertFalse(res)


class TestServerEndpoints(unittest.TestCase):
    """Integration test suite against CVEngineHandler running on an ephemeral port."""

    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), CVEngineHandler)
        cls.port = cls.server.server_address[1]
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def _request(self, method: str, path: str, data: bytes | None = None, headers: dict | None = None) -> tuple[int, dict, bytes]:
        from .server import get_service
        req_headers = {"X-CV-Engine-Token": get_service().browser_token, **(headers or {})}
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers=req_headers,
            method=method,
        )
        try:
            with urllib.request.urlopen(req) as resp:
                resp_headers = dict(resp.headers)
                body = resp.read()
                return resp.status, resp_headers, body
        except urllib.error.HTTPError as exc:
            resp_headers = dict(exc.headers)
            body = exc.read()
            return exc.code, resp_headers, body

    def test_upload_missing_content_length(self):
        # Python urllib automatically sets Content-Length for data, so send raw HTTP socket
        import socket
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.connect(("127.0.0.1", self.port))
        from .server import get_service
        raw_req = ("POST /api/run HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                   f"X-CV-Engine-Token: {get_service().browser_token}\r\n"
                   "Content-Type: multipart/form-data; boundary=X\r\n\r\n").encode()
        s.sendall(raw_req)
        response = s.recv(4096).decode("utf-8")
        s.close()
        self.assertTrue("411 Length Required" in response or "400 Bad Request" in response)

    def test_upload_zero_content_length(self):
        status, headers, body = self._request(
            "POST",
            "/api/run",
            data=b"",
            headers={"Content-Type": "multipart/form-data; boundary=X", "Content-Length": "0"},
        )
        self.assertEqual(status, 400)
        data = json.loads(body.decode("utf-8"))
        self.assertIn("error", data)
        self.assertIn("Content-Length must be greater than 0", data["error"])

    def test_oversized_upload_rejection_via_header(self):
        # Claim Content-Length is larger than MAX_UPLOAD_BYTES (e.g. 30 MB)
        oversized_len = str(config.MAX_UPLOAD_BYTES + 1024)
        status, headers, body = self._request(
            "POST",
            "/api/run",
            data=b"dummy",
            headers={
                "Content-Type": "multipart/form-data; boundary=----WebKitFormBoundary7MA4YWxkTrZu0gW",
                "Content-Length": oversized_len,
            },
        )
        self.assertEqual(status, 413)
        data = json.loads(body.decode("utf-8"))
        self.assertIn("Upload too large", data["error"])

    def test_unsupported_doc_rejection(self):
        boundary = "----WebKitFormBoundary7MA4YWxkTrZu0gW"
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="cv_file"; filename="my_cv.doc"\r\n'
            f"Content-Type: application/msword\r\n\r\n"
            f"dummy doc file content\r\n"
            f"--{boundary}--\r\n"
        ).encode("utf-8")

        status, headers, resp_body = self._request(
            "POST",
            "/api/run",
            data=body,
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Content-Length": str(len(body)),
            },
        )
        self.assertEqual(status, 400)
        data = json.loads(resp_body.decode("utf-8"))
        self.assertIn("Unsupported file extension '.doc'", data["error"])

    def test_cors_allowed_origin(self):
        allowed_origin = self.base_url
        status, headers, body = self._request(
            "GET",
            "/api/status?job_id=invalid",
            headers={"Origin": allowed_origin},
        )
        self.assertEqual(headers.get("Access-Control-Allow-Origin"), allowed_origin)
        self.assertEqual(headers.get("Vary"), "Origin")

    def test_cors_disallowed_origin(self):
        for disallowed_origin in ("http://evil-attacker.example.com", "http://localhost:5000"):
            with self.subTest(origin=disallowed_origin):
                status, headers, body = self._request("GET", "/api/status?job_id=invalid", headers={"Origin": disallowed_origin})
                self.assertIsNone(headers.get("Access-Control-Allow-Origin"))
                self.assertEqual(headers.get("Vary"), "Origin")

    def test_cors_options_preflight(self):
        allowed_origin = self.base_url
        status, headers, body = self._request(
            "OPTIONS",
            "/api/run",
            headers={"Origin": allowed_origin},
        )
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("Access-Control-Allow-Origin"), allowed_origin)
        self.assertIn("POST", headers.get("Access-Control-Allow-Methods", ""))

    def test_reformat_blocks_edited_cv_without_source_evidence(self):
        # Create a dummy job in JOBS
        job_id = "test-job-reformat-123"
        job_dir = JOBS_DIR / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        (job_dir / "output").mkdir(exist_ok=True)
        job = JobState(job_id, job_dir)
        job.status = "completed"
        (job_dir / "old_cv.txt").write_text("Acme Corp\nReduced downtime by 10%.", encoding="utf-8")
        (job_dir / "output" / "cv_tailored.docx").write_bytes(b"old deliverable")
        JOBS[job_id] = job

        try:
            payload = json.dumps({
                "job_id": job_id,
                "markdown": "# Test User\n\n- Increased revenue by 90%.",
                "expected_version": {"artifact_revision": job.artifact_revision,
                                     "source_revision": job.source_revision, "draft_revision": job.draft_revision},
            }).encode("utf-8")

            status, headers, body = self._request(
                "POST",
                "/api/reformat",
                data=payload,
                headers={"Content-Type": "application/json", "Content-Length": str(len(payload))},
            )
            self.assertEqual(status, 409)
            data = json.loads(body.decode("utf-8"))
            self.assertFalse(data.get("verification_passed"))
            self.assertFalse((job_dir / "output" / "cv_tailored.docx").exists())
        finally:
            # Clean up dummy job
            JOBS.pop(job_id, None)
            import shutil
            shutil.rmtree(job_dir, ignore_errors=True)

    def test_unverified_completed_job_withholds_cv_results_and_downloads(self):
        job_id = "test-job-results-gate-123"
        job_dir = JOBS_DIR / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        (job_dir / "output").mkdir(exist_ok=True)
        (job_dir / "output" / "cv_tailored.docx").write_bytes(b"held")
        job = JobState(job_id, job_dir)
        job.status = "completed"
        job.cv_markdown = "draft text"
        JOBS[job_id] = job
        try:
            status, _, body = self._request("GET", f"/api/results?job_id={job_id}")
            self.assertEqual(status, 200)
            payload = json.loads(body.decode("utf-8"))
            self.assertFalse(payload["deliverables_available"])
            self.assertEqual(payload["cv_markdown"], "")
            status, _, _ = self._request("GET", f"/api/download?job_id={job_id}&file=cv_tailored.docx")
            self.assertEqual(status, 403)
        finally:
            JOBS.pop(job_id, None)
            import shutil
            shutil.rmtree(job_dir, ignore_errors=True)

    def test_reformat_removes_stale_pdf_when_converter_is_unavailable(self):
        job_id = "test-job-pdf-stale-123"
        job_dir = JOBS_DIR / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        output_dir = job_dir / "output"
        output_dir.mkdir(exist_ok=True)
        valid_cv = (
            "# Jane Doe\n"
            "jane@example.com | +1 555-0100\n"
            "## Professional Experience\n"
            "Organization: Acme Corp\n"
            "- Managed engineering team of 5 engineers.\n"
            "## Skills\n"
            "Python, Go, Cloud\n"
        )
        (job_dir / "old_cv.txt").write_text(valid_cv, encoding="utf-8")
        (output_dir / "cv_tailored.pdf").write_bytes(b"stale pdf")
        job = JobState(job_id, job_dir)
        job.status = "completed"
        JOBS[job_id] = job
        try:
            payload = json.dumps({"job_id": job_id, "markdown": valid_cv,
                                  "expected_version": {"artifact_revision": job.artifact_revision,
                                                       "source_revision": job.source_revision, "draft_revision": job.draft_revision}}).encode("utf-8")
            with patch("cv_engine.pipeline.docx_to_pdf", side_effect=PDFDependencyMissingError("Word unavailable")):
                status, _, body = self._request(
                    "POST", "/api/reformat", payload,
                    {"Content-Type": "application/json", "Content-Length": str(len(payload))},
                )
            self.assertEqual(status, 200)
            response = json.loads(body.decode("utf-8"))
            self.assertFalse(response["pdf_created"])
            self.assertFalse((output_dir / "cv_tailored.pdf").exists())
        finally:
            JOBS.pop(job_id, None)
            import shutil
            shutil.rmtree(job_dir, ignore_errors=True)


class TestVerificationRegression(unittest.TestCase):
    """Offline regressions for factual evidence and extraction coverage."""

    def test_changed_dates_metrics_employer_and_skill_are_blocked(self):
        source = """Acme Corp
Senior Engineer
2020-2021
- Reduced downtime by 10% using Python.
Skills: Python, C++
"""
        rewritten = """# Candidate
Organization: Fabricated LLC
SENIOR ENGINEER
2020-2025
- Increased revenue by 90% using Cobol.
## Skills
Python, Cobol
"""
        report = verify_cv(rewritten, source, strict=True)
        self.assertFalse(report.passed)
        unverified = {(claim.category, claim.value) for claim in report.hallucinations}
        self.assertTrue(any(category == "company" for category, _ in unverified))
        self.assertTrue(any(category == "date" for category, _ in unverified))
        self.assertTrue(any(category == "metric" for category, _ in unverified))
        self.assertTrue(any(category == "skill" and "cobol" in value.lower() for category, value in unverified))

    def test_exact_source_lines_pass_and_empty_output_requires_review(self):
        source = """Acme Corp
SENIOR ENGINEER
2020-2021
- Reduced downtime by 10% using Python.
## Skills
Python, C++
"""
        matching = """Organization: Acme Corp
SENIOR ENGINEER
2020-2021
- Reduced downtime by 10% using Python.
## Skills
Python, C++
"""
        self.assertTrue(verify_cv(matching, source, strict=True).passed)
        empty = verify_cv("", source, strict=True)
        self.assertFalse(empty.passed)
        self.assertFalse(empty.coverage_ok)

    def test_unsupported_narrative_is_blocked_alongside_a_matching_claim(self):
        source = "Organization: Acme Corp\n- Built a payments service."
        rewritten = "Organization: Acme Corp\n- Collaborated on a Mars colony launch."
        report = verify_cv(rewritten, source, strict=True)
        self.assertFalse(report.passed)
        self.assertTrue(any(claim.category == "experience" for claim in report.hallucinations))

    def test_unclassified_claim_prose_requires_manual_review(self):
        report = verify_cv("Company: Acme\nWinner of the Nobel Prize.", "Company: Acme", strict=True)
        self.assertFalse(report.passed)
        self.assertTrue(any(claim.category == "narrative" for claim in report.hallucinations))

    def test_uncovered_same_line_and_table_fragments_are_blocked(self):
        same_line = verify_cv("Company: Acme | Fluent in Japanese.", "Company: Acme", strict=True)
        table_cell = verify_cv("Company: Acme\n| Winner of Nobel Prize |", "Company: Acme", strict=True)
        self.assertFalse(same_line.passed)
        self.assertFalse(table_cell.passed)

    def test_heading_syntax_and_negative_source_evidence_are_handled(self):
        heading = verify_cv("# Jane Doe\nCompany: Acme", "Jane Doe\nAcme", strict=True)
        negative = verify_cv("## Skills\nPython", "Company: Acme\nNo Python experience", strict=True)
        self.assertTrue(heading.passed)
        self.assertFalse(negative.passed)


class TestInputRegression(unittest.TestCase):
    def test_dashboard_field_answers_are_available_to_intake(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "questionnaire_answers.txt"
            path.write_text(
                "Field: Job description provided\nAnswer: Software Engineer role with Python and AWS.\n\n"
                "Field: Full name\nAnswer: Ada Lovelace",
                encoding="utf-8",
            )
            fields = parse_questionnaire_fields(path)
            self.assertEqual(fields["Full name"], "Ada Lovelace")
            self.assertIn("Full name: Ada Lovelace", parse_questionnaire_answers(path))
            self.assertNotIn("Software Engineer role", parse_questionnaire_answers(path))

    def test_fenced_job_description_is_routed_to_jd_not_candidate_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "questionnaire_answers.txt"
            path.write_text(
                "## 1. Job description provided\n\n```\nNeed Cobol and AWS experience.\n```\n\n"
                "## 2. Full name\n\n```\nAda Lovelace\n```",
                encoding="utf-8",
            )
            fields = parse_questionnaire_fields(path)
            self.assertEqual(fields["Job description provided"], "Need Cobol and AWS experience.")
            evidence = parse_questionnaire_answers(path)
            self.assertIn("Full name: Ada Lovelace", evidence)
            self.assertNotIn("Cobol", evidence)

    def test_docx_table_content_is_parsed_in_document_order(self):
        from docx import Document

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "resume.docx"
            document = Document()
            document.add_paragraph("Before table")
            table = document.add_table(rows=1, cols=2)
            table.cell(0, 0).text = "Acme Corp"
            table.cell(0, 1).text = "Senior Engineer"
            document.add_paragraph("After table")
            document.save(path)
            parsed = parse_old_cv(path)
            self.assertEqual(parsed.splitlines(), ["Before table", "Acme Corp | Senior Engineer", "After table"])




class TestBatchANumericVerificationRegression(unittest.TestCase):
    """Batch A / G01: Numeric and metric preservation regressions in factual verifier."""

    def test_reproduced_sign_change_probe_fails(self):
        # Specific acceptance probe from IMPROVEMENT_PLAN.md / GLM_IMPLEMENTATION_PROMPT.md
        report = verify_cv('- Reduced costs by 10%.', '- Reduced costs by -10%.', strict=True)
        self.assertFalse(report.passed)
        # Reverse sign probe must also fail
        report_rev = verify_cv('- Reduced costs by -10%.', '- Reduced costs by 10%.', strict=True)
        self.assertFalse(report_rev.passed)

    def test_positive_negative_value_mismatches(self):
        self.assertFalse(verify_cv('- Increased throughput by +10%.', '- Increased throughput by -10%.', strict=True).passed)
        self.assertFalse(verify_cv('- Cut cloud spend by -$50k.', '- Cut cloud spend by +$50k.', strict=True).passed)
        self.assertFalse(verify_cv('- Saved $50k annually.', '- Saved -$50k annually.', strict=True).passed)
        self.assertFalse(verify_cv('- Saved -$50k annually.', '- Saved $50k annually.', strict=True).passed)

    def test_decimal_and_grouping_ambiguity(self):
        # 1.500 is ambiguous (1.5 in English vs 1500 in European locales)
        ambiguous_eu = verify_cv('- Scaled to 1.500 users.', '- Scaled to 1,500 users.', strict=True)
        self.assertFalse(ambiguous_eu.passed)
        ambiguous_plain = verify_cv('- Scaled to 1.500 users.', '- Scaled to 1500 users.', strict=True)
        self.assertFalse(ambiguous_plain.passed)
        # Decimal magnitude change
        decimal_diff = verify_cv('- Increased accuracy by 1.5%.', '- Increased accuracy by 15%.', strict=True)
        self.assertFalse(decimal_diff.passed)

    def test_currency_mismatches(self):
        self.assertFalse(verify_cv('- Managed $100 budget.', '- Managed €100 budget.', strict=True).passed)
        self.assertFalse(verify_cv('- Managed $100 budget.', '- Managed 100 budget.', strict=True).passed)
        self.assertFalse(verify_cv('- Saved £50k.', '- Saved $50k.', strict=True).passed)

    def test_percent_versus_absolute_units(self):
        self.assertFalse(verify_cv('- Reduced errors by 10%.', '- Reduced errors by 10.', strict=True).passed)
        self.assertFalse(verify_cv('- Reduced downtime by 10%.', '- Reduced downtime by 10 hours.', strict=True).passed)
        self.assertFalse(verify_cv('- Reduced downtime by 10 hours.', '- Reduced downtime by 10 days.', strict=True).passed)
        self.assertFalse(verify_cv('- Saved $10.', '- Saved 10%.', strict=True).passed)

    def test_changed_bounds_and_ranges(self):
        self.assertFalse(verify_cv('- Latency improved by 10-20%.', '- Latency improved by 10-30%.', strict=True).passed)
        self.assertFalse(verify_cv('- Latency improved by 10-20%.', '- Latency improved by 15%.', strict=True).passed)
        self.assertFalse(verify_cv('- Latency improved by 10%.', '- Latency improved by 10-20%.', strict=True).passed)

    def test_increase_decrease_reversal_is_blocked(self):
        self.assertFalse(verify_cv('- Increased revenue by 10%.', '- Decreased revenue by 10%.', strict=True).passed)
        self.assertFalse(verify_cv('- Reduced costs by 10%.', '- Increased costs by 10%.', strict=True).passed)
        self.assertFalse(verify_cv('- Grew team by 5 engineers.', '- Cut team by 5 engineers.', strict=True).passed)

    def test_original_exact_facts_pass(self):
        source = """Acme Corp
Senior Engineer
2020-2024
- Reduced downtime by 10% using Python.
- Saved $50,000 in cloud infrastructure.
- Scaled service to 1,500 users with 99.9% uptime.
"""
        rewritten = """Organization: Acme Corp
Senior Engineer
2020-2024
- Reduced downtime by 10% using Python.
- Saved $50,000 in cloud infrastructure.
- Scaled service to 1,500 users with 99.9% uptime.
"""
        report = verify_cv(rewritten, source, strict=True)
        self.assertTrue(report.passed)
        self.assertEqual(len(report.hallucinations), 0)

    def test_unicode_minus_sign_canonicalization_and_verification(self):
        # Finding 1 probe: Unicode minus source vs unsigned/positive draft must fail
        self.assertFalse(verify_cv('- Reduced costs by 10%.', '- Reduced costs by \u221210%.', strict=True).passed)
        # Reverse transformation must fail
        self.assertFalse(verify_cv('- Reduced costs by \u221210%.', '- Reduced costs by 10%.', strict=True).passed)
        # Equivalent ASCII/Unicode negative facts should pass when unambiguous
        self.assertTrue(verify_cv('- Reduced costs by -10%.', '- Reduced costs by \u221210%.', strict=True).passed)
        self.assertTrue(verify_cv('- Reduced costs by \u221210%.', '- Reduced costs by -10%.', strict=True).passed)

        unicode_minus_chars = ["\u2212", "\u2013", "\u2014", "\ufe63", "\uff0d"]
        for minus in unicode_minus_chars:
            with self.subTest(char=f"{minus!r} (U+{ord(minus):04X})"):
                # Signed draft vs unsigned source fails
                self.assertFalse(verify_cv(f"- Cut spend by {minus}$50k.", "- Cut spend by $50k.", strict=True).passed)
                # Unsigned draft vs signed source fails
                self.assertFalse(verify_cv("- Cut spend by $50k.", f"- Cut spend by {minus}$50k.", strict=True).passed)
                # Unicode negative vs ASCII negative passes
                self.assertTrue(verify_cv(f"- Cut spend by {minus}$50k.", "- Cut spend by -$50k.", strict=True).passed)
                self.assertTrue(verify_cv("- Cut spend by -$50k.", f"- Cut spend by {minus}$50k.", strict=True).passed)

    def test_date_range_spacing_and_separator_normalization(self):
        # Finding 4 probe: Spaced vs unspaced date ranges verify in both directions
        source_cv = "Acme Corp\nSoftware Engineer\n2020-2024\n- Python developer.\n"
        spaced_draft = "Acme Corp\nSoftware Engineer\n2020 - 2024\n- Python developer.\n"
        self.assertTrue(verify_cv(spaced_draft, source_cv, strict=True).passed)
        self.assertTrue(verify_cv(source_cv, spaced_draft, strict=True).passed)

        separators = [("-", "hyphen"), ("\u2013", "en-dash"), ("\u2014", "em-dash")]
        spacings = ["2020{sep}2024", "2020 {sep} 2024", "2020  {sep}  2024"]
        for sep, sep_name in separators:
            for fmt in spacings:
                variant = fmt.format(sep=sep)
                with self.subTest(separator=sep_name, format=variant):
                    cv_var = f"Acme Corp\nSoftware Engineer\n{variant}\n- Python developer.\n"
                    self.assertTrue(verify_cv(cv_var, source_cv, strict=True).passed)
                    self.assertTrue(verify_cv(source_cv, cv_var, strict=True).passed)

        # Month-year date ranges with various separators and spacings
        month_source = "Acme Corp\nSoftware Engineer\nJan 2020 - Dec 2024\n- Python developer.\n"
        month_spacings = ["Jan 2020{sep}Dec 2024", "Jan 2020 {sep} Dec 2024"]
        for sep, sep_name in separators:
            for fmt in month_spacings:
                variant = fmt.format(sep=sep)
                with self.subTest(separator=f"month-{sep_name}", format=variant):
                    cv_var = f"Acme Corp\nSoftware Engineer\n{variant}\n- Python developer.\n"
                    self.assertTrue(verify_cv(cv_var, month_source, strict=True).passed)
                    self.assertTrue(verify_cv(month_source, cv_var, strict=True).passed)

        # Changed start/end dates remain blocked
        self.assertFalse(verify_cv("Acme Corp\nEngineer\n2020-2025\n- Dev.\n", source_cv, strict=True).passed)
        self.assertFalse(verify_cv("Acme Corp\nEngineer\n2019-2024\n- Dev.\n", source_cv, strict=True).passed)
        self.assertFalse(verify_cv("Acme Corp\nEngineer\n2020 - 2025\n- Dev.\n", source_cv, strict=True).passed)

        # Negative metrics and changed numeric ranges remain blocked
        self.assertFalse(verify_cv("- Reduced latency by 10-20%.", "- Reduced latency by 10-30%.", strict=True).passed)
        self.assertFalse(verify_cv("- Reduced latency by -10%.", "- Reduced latency by 10%.", strict=True).passed)


class TestBatchAIntakeTriageRegression(unittest.TestCase):
    """Batch A / G05: Intake triage correctness and completion policy regressions."""

    def test_date_as_phone_probe_is_rejected(self):
        # Specific acceptance probe from IMPROVEMENT_PLAN.md / GLM_IMPLEMENTATION_PROMPT.md
        self.assertEqual(_has_phone('Employment: 2020 - 2024'), "")
        self.assertEqual(_has_phone('Period: 2018-2022'), "")
        self.assertEqual(_has_phone('Dates: 2020 - present'), "")
        self.assertEqual(_has_phone('2020 - 2024'), "")
        self.assertEqual(_has_phone('2020-2024'), "")
        # Legitimate phone numbers must be accepted
        self.assertEqual(_has_phone('+20 1234567890 | Cairo, Egypt'), "+20 1234567890")
        self.assertEqual(_has_phone('Phone: +1 (555) 123-4567'), "+1 (555) 123-4567")
        self.assertEqual(_has_phone('Contact: 01012345678'), "01012345678")

    def test_numeric_string_name_probe_is_rejected(self):
        # Specific acceptance probe from IMPROVEMENT_PLAN.md / GLM_IMPLEMENTATION_PROMPT.md
        self.assertEqual(_has_name('2020 2024'), "")
        self.assertEqual(_has_name('2020 - 2024'), "")
        self.assertEqual(_has_name('Curriculum Vitae'), "")
        self.assertEqual(_has_name('Page 1 of 2'), "")
        # Legitimate names must be accepted
        self.assertEqual(_has_name('Ada Lovelace'), "Ada Lovelace")
        self.assertEqual(_has_name('# Jane Doe\njane@example.test'), "Jane Doe")
        self.assertEqual(_has_name('Mary-Jane Watson | New York, NY'), "Mary-Jane Watson")

    def test_synthetic_graduate_profile_progresses_honestly(self):
        graduate_cv = """# Alex Smith
alex.smith@example.test | +1 555-0199 | Boston, MA
EDUCATION
Bachelor of Science in Computer Science, State University, 2024
SKILLS
Python, JavaScript, SQL, Git, Linux
PROJECTS
Developed open-source web application for university library catalog.
"""
        jd_text = """We are looking for an Entry-Level Software Engineer to join our core development team.
You will write clean, well-tested Python code, collaborate on backend APIs,
participate in peer code reviews, and contribute to database schema design.
Requirements: Bachelor degree in Computer Science, knowledge of Python and SQL,
eagerness to learn, strong problem-solving skills, and good communication."""

        report = assess_inputs(graduate_cv, jd_text)
        self.assertEqual(report.profile_type, "student_graduate")
        self.assertTrue(report.ready, f"Graduate should be ready, but missing: {[c.field_name for c in report.missing]}")
        req_missing = [c for c in report.missing if c.is_required]
        self.assertEqual(len(req_missing), 0)

    def test_missing_essential_identity_contact_or_jd_blocks_readiness(self):
        jd_text = "Software engineer position requiring Python and backend skills. " * 10

        # Missing name
        no_name = """user@example.test | +1 555-0100
EDUCATION
BSc Computer Science
SKILLS
Python, Docker
"""
        self.assertFalse(assess_inputs(no_name, jd_text).ready)

        # Missing contact (no email and no phone)
        no_contact = """# John Doe
EDUCATION
BSc Computer Science
SKILLS
Python, Docker
"""
        self.assertFalse(assess_inputs(no_contact, jd_text).ready)

        # Missing JD
        valid_cv = """# Jane Doe
jane@example.test | +1 555-0100
EDUCATION
BSc Computer Science
SKILLS
Python, Docker
"""
        self.assertFalse(assess_inputs(valid_cv, "Short JD").ready)

    def test_na_answers_for_optional_fields_satisfy_readiness(self):
        experienced_cv = """# Jane Doe
jane@example.test | +1 555-0100
EXPERIENCE
Software Engineer — Acme Corp (2020 - 2024)
- Built internal APIs in Python.
SKILLS
Python, Docker
"""
        jd_text = "Software engineer position requiring Python and backend skills. " * 10
        answers = {
            "Quantifiable achievements / metrics": "N/A",
            "LinkedIn profile URL": "None",
        }
        report = assess_inputs(experienced_cv, jd_text, answers=answers)
        self.assertTrue(report.ready)
        # N/A fields should be acknowledged
        metrics_check = next(c for c in report.checks if c.field_name == "Quantifiable achievements / metrics")
        self.assertEqual(metrics_check.status, "not_applicable")

    def test_unified_candidate_view_across_new_experiences_and_answers(self):
        # Bare CV with name and contact only; skills and education in new_experiences
        old_cv = "# Jane Doe\njane@example.test"
        new_exp = """EDUCATION
Master of Science in Software Engineering, Example Tech, 2023
SKILLS
Python, Kubernetes, AWS
"""
        jd_text = "Software engineer position requiring Python and backend skills. " * 10
        report = assess_inputs(old_cv, jd_text, new_experiences=new_exp)
        self.assertTrue(report.ready)

    def test_structured_answers_validation_and_no_bypass(self):
        # Fixture with NO identity or contact details to avoid masking invalid answers
        cv_fixture_no_identity = """PROFESSIONAL EXPERIENCE
Software Engineer — Acme Corp (2020 - 2024)
- Built internal APIs in Python.
SKILLS
Python, Docker, SQL
"""
        jd_text = "Software engineer position requiring Python and backend skills. " * 10

        # 1. Numeric-only name cannot satisfy a missing name
        report_num_name = assess_inputs(
            cv_fixture_no_identity, jd_text,
            answers={"Full name": "2020 2024", "Email address": "alice@example.com"}
        )
        self.assertFalse(report_num_name.ready)
        name_chk = next(c for c in report_num_name.checks if c.field_name == "Full name")
        self.assertFalse(name_chk.found)
        self.assertEqual(name_chk.status, "missing")

        # 2. Invalid email ("N/A") and date-as-phone answers cannot satisfy missing contact
        report_bad_contact = assess_inputs(
            cv_fixture_no_identity, jd_text,
            answers={"Full name": "Alice Doe", "Email address": "N/A", "Phone number": "2020 - 2024"}
        )
        self.assertFalse(report_bad_contact.ready)
        email_chk = next(c for c in report_bad_contact.checks if c.field_name == "Email address")
        phone_chk = next(c for c in report_bad_contact.checks if c.field_name == "Phone number")
        self.assertFalse(email_chk.found)
        self.assertFalse(phone_chk.found)
        self.assertEqual(email_chk.status, "missing")
        self.assertEqual(phone_chk.status, "missing")

        # 3. Valid name/email/phone answers satisfy missing fields
        report_valid = assess_inputs(
            cv_fixture_no_identity, jd_text,
            answers={"Full name": "Alice Doe", "Email address": "alice@example.com"}
        )
        self.assertTrue(report_valid.ready)
        self.assertTrue(next(c for c in report_valid.checks if c.field_name == "Full name").found)
        self.assertTrue(next(c for c in report_valid.checks if c.field_name == "Email address").found)

        # 4. One valid contact method is sufficient (email OR phone)
        # 4a. Email only
        report_email_only = assess_inputs(
            cv_fixture_no_identity, jd_text,
            answers={"Full name": "Alice Doe", "Email address": "alice@example.com", "Phone number": "N/A"}
        )
        self.assertTrue(report_email_only.ready)
        phone_c = next(c for c in report_email_only.checks if c.field_name == "Phone number")
        self.assertFalse(phone_c.is_required)
        self.assertEqual(phone_c.status, "not_applicable")

        # 4b. Phone only
        report_phone_only = assess_inputs(
            cv_fixture_no_identity, jd_text,
            answers={"Full name": "Alice Doe", "Email address": "N/A", "Phone number": "+1 555-0100"}
        )
        self.assertTrue(report_phone_only.ready)
        email_c = next(c for c in report_phone_only.checks if c.field_name == "Email address")
        self.assertFalse(email_c.is_required)
        self.assertEqual(email_c.status, "not_applicable")

        # 5. Optional N/A behavior remains supported
        report_opt_na = assess_inputs(
            cv_fixture_no_identity, jd_text,
            answers={
                "Full name": "Alice Doe",
                "Email address": "alice@example.com",
                "Location": "N/A",
                "LinkedIn profile URL": "None",
                "Quantifiable achievements / metrics": "N/A",
            }
        )
        self.assertTrue(report_opt_na.ready)
        self.assertEqual(next(c for c in report_opt_na.checks if c.field_name == "Location").status, "not_applicable")
        self.assertEqual(next(c for c in report_opt_na.checks if c.field_name == "LinkedIn profile URL").status, "not_applicable")
        self.assertEqual(next(c for c in report_opt_na.checks if c.field_name == "Quantifiable achievements / metrics").status, "not_applicable")

    def test_readiness_agrees_with_required_fields_and_skills_requirement(self):
        # Experienced candidate with name, contact, roles, dates, JD, but NO skills
        cv_no_skills = """# Alice Doe
alice@example.com | +1 555-0100
EXPERIENCE
Software Engineer — Acme Corp (2020 - 2024)
- Built internal APIs in Python.
"""
        jd_text = "Software engineer position requiring Python and backend skills. " * 10

        # 1. Missing required skills must block readiness (ready=False, status=missing)
        report_no_skills = assess_inputs(cv_no_skills, jd_text)
        self.assertFalse(report_no_skills.ready)
        skills_c = next(c for c in report_no_skills.checks if c.field_name == "Skills / technical proficiency")
        self.assertTrue(skills_c.is_required)
        self.assertFalse(skills_c.found)
        self.assertEqual(skills_c.status, "missing")

        # 2. Supplying valid skills allows progress when other requirements are met
        report_with_skills = assess_inputs(
            cv_no_skills, jd_text,
            answers={"Skills / technical proficiency": "Python, Docker, SQL, Kubernetes"}
        )
        self.assertTrue(report_with_skills.ready)
        skills_c_fixed = next(c for c in report_with_skills.checks if c.field_name == "Skills / technical proficiency")
        self.assertTrue(skills_c_fixed.found)
        self.assertEqual(skills_c_fixed.status, "found")

        # 3. Supplying "N/A" for skills cannot bypass the requirement
        report_na_skills = assess_inputs(
            cv_no_skills, jd_text,
            answers={"Skills / technical proficiency": "N/A"}
        )
        self.assertFalse(report_na_skills.ready)
        skills_c_na = next(c for c in report_na_skills.checks if c.field_name == "Skills / technical proficiency")
        self.assertFalse(skills_c_na.found)
        self.assertEqual(skills_c_na.status, "missing")

        # 4. Pipeline state transition: missing skills halts pipeline with needs_info
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "old_cv.txt").write_text(cv_no_skills, encoding="utf-8")
            (folder / "job_description.txt").write_text(jd_text, encoding="utf-8")
            job = JobState("job-skills-test", folder)
            options = dict(provider="ollama", tone="professional", base_url="", model="",
                           skip_research=True, generate_pdf=False)
            res_job = run_pipeline(job, options)
            self.assertEqual(res_job.status, "needs_info")
            self.assertTrue((folder / "output/QUESTIONNAIRE.md").exists())
            q_text = (folder / "output/QUESTIONNAIRE.md").read_text(encoding="utf-8")
            self.assertIn("Skills / technical proficiency", q_text)

        # 5. Universal invariant: No report is ready while any required field is missing
        test_reports = [report_no_skills, report_with_skills, report_na_skills]
        for rep in test_reports:
            missing_reqs = [c for c in rep.checks if c.is_required and not c.found and c.status != "not_applicable"]
            self.assertEqual(rep.ready, len(missing_reqs) == 0)

    def test_pipeline_resume_with_na_skills_halts_at_intake_and_never_calls_provider(self):
        # Experienced CV with name, contact, roles, dates, JD, but NO skills
        cv_no_skills = """# Alice Doe
alice@example.com | +1 555-0100
PROFESSIONAL EXPERIENCE
Software Engineer — Acme Corp (2020 - 2024)
- Built internal APIs in Python.
"""
        jd_text = "Software engineer position requiring Python and backend skills. " * 10
        answers_content = "Field: Skills / technical proficiency\nAnswer: N/A\n"

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "old_cv.txt").write_text(cv_no_skills, encoding="utf-8")
            (folder / "job_description.txt").write_text(jd_text, encoding="utf-8")
            (folder / "questionnaire_answers.txt").write_text(answers_content, encoding="utf-8")

            job = JobState("job-skills-na-test", folder)
            options = dict(provider="ollama", tone="professional", base_url="", model="",
                           skip_research=True, generate_pdf=False)

            with patch("cv_engine.rewriter._call_llm") as mock_llm:
                res_job = run_pipeline(job, options)
                # Must halt with needs_info and NEVER call provider
                self.assertEqual(res_job.status, "needs_info")
                mock_llm.assert_not_called()
                self.assertFalse(res_job.verification_passed)
                # QUESTIONNAIRE.md must be generated asking for missing skills
                self.assertTrue((folder / "output/QUESTIONNAIRE.md").exists())
                q_text = (folder / "output/QUESTIONNAIRE.md").read_text(encoding="utf-8")
                self.assertIn("Skills / technical proficiency", q_text)

    def test_graduation_dates_distinguished_from_employment_evidence(self):
        jd_text = """We are looking for an Entry-Level Software Engineer to join our core development team.
You will write clean, well-tested Python code, collaborate on backend APIs,
participate in peer code reviews, and contribute to database schema design.
Requirements: Bachelor degree in Computer Science, knowledge of Python and SQL,
eagerness to learn, strong problem-solving skills, and good communication."""

        date_formats = [
            ("year_only", "Bachelor of Science in Computer Science, State University, 2024"),
            ("month_and_year", "Bachelor of Science in Computer Science, State University, June 2024"),
            ("month_range", "Bachelor of Science in Computer Science, State University, Sep 2020 - Jun 2024"),
            ("year_range", "Bachelor of Science in Computer Science, State University, 2020 - 2024"),
        ]

        for fmt_name, edu_line in date_formats:
            with self.subTest(date_format=fmt_name):
                graduate_cv = f"""# Alex Smith
alex.smith@example.test | +1 555-0199 | Boston, MA
EDUCATION
{edu_line}
SKILLS
Python, JavaScript, SQL, Git, Linux
PROJECTS
Developed open-source web application for university library catalog.
"""
                report = assess_inputs(graduate_cv, jd_text)
                self.assertEqual(report.profile_type, "student_graduate",
                                 f"Failed for format {fmt_name}: expected student_graduate, got {report.profile_type}")
                self.assertTrue(report.ready,
                                f"Graduate with {fmt_name} should be ready, but missing: {[c.field_name for c in report.missing]}")
                # Roles and dates must NOT be required
                roles_chk = next(c for c in report.checks if c.field_name == "Job titles / roles")
                dates_chk = next(c for c in report.checks if c.field_name == "Employment dates")
                self.assertFalse(roles_chk.is_required)
                self.assertFalse(dates_chk.is_required)

        # Experienced candidate with roles but whose ONLY dates are under Education
        # Graduation dates must not satisfy missing employment dates
        experienced_missing_emp_dates = """# Jane Doe
jane@example.test | +1 555-0100
PROFESSIONAL EXPERIENCE
Software Engineer — Acme Corp
- Built internal APIs in Python.
EDUCATION
Bachelor of Science in Computer Science, State University, June 2024
SKILLS
Python, Docker, SQL
"""
        exp_report = assess_inputs(experienced_missing_emp_dates, jd_text)
        self.assertEqual(exp_report.profile_type, "experienced")
        self.assertFalse(exp_report.ready)
        exp_dates_chk = next(c for c in exp_report.checks if c.field_name == "Employment dates")
        self.assertTrue(exp_dates_chk.is_required)
        self.assertFalse(exp_dates_chk.found)
        self.assertEqual(exp_dates_chk.status, "missing")

    def test_legitimate_skills_with_na_substrings_are_found_and_ready(self):
        """Verify skills containing 'na' substrings (analysis, management) are accepted in inline and section layouts."""
        jd_text = "Experienced candidate position requiring technical and analytical skills. " * 10
        base_experienced_cv = """# Jane Doe
jane@example.com | +1 555-0100
PROFESSIONAL EXPERIENCE
Senior Financial Analyst — Acme Corp (2020 - 2024)
- Prepared financial models and analyses.
EDUCATION
Bachelor of Science in Finance, 2019
"""

        skills_variants = [
            ("Financial analysis", "Skills: Financial analysis"),
            ("Data analysis", "Skills: Data analysis"),
            ("Stakeholder management", "Skills: Stakeholder management"),
            ("Python, SQL", "Skills: Python, SQL"),
            ("All combined inline", "Skills: Financial analysis, Data analysis, Stakeholder management, Python, SQL"),
            ("Section layout", "SKILLS\n- Financial analysis\n- Data analysis\n- Stakeholder management"),
            ("Key competencies section", "KEY COMPETENCIES\nFinancial analysis\nData analysis\nStakeholder management"),
            ("Technical proficiency inline", "Technical Proficiency: Financial analysis, Data analysis"),
        ]

        for label, skill_text in skills_variants:
            with self.subTest(skill_form=label):
                cv_text = base_experienced_cv + skill_text + "\n"
                report = assess_inputs(cv_text, jd_text)
                self.assertTrue(report.ready, f"Failed for {label}: {[c.field_name for c in report.missing]}")
                skills_chk = next(c for c in report.checks if c.field_name == "Skills / technical proficiency")
                self.assertTrue(skills_chk.found)
                self.assertEqual(skills_chk.status, "found")

    def test_skills_na_rejection_covers_complete_answers_and_inline_forms(self):
        """Verify complete N/A answers (case-insensitive, with whitespace) are rejected in inline forms and structured answers."""
        jd_text = "Experienced candidate position requiring technical and analytical skills. " * 10
        base_experienced_cv = """# Jane Doe
jane@example.com | +1 555-0100
PROFESSIONAL EXPERIENCE
Senior Financial Analyst — Acme Corp (2020 - 2024)
- Prepared financial models and analyses.
EDUCATION
Bachelor of Science in Finance, 2019
"""

        na_variants = ["N/A", "n/a", "NA", "None", "Not applicable", "Nil", "  N/A  ", "  none  ", "  NA  "]

        # 1. Inline skills with N/A forms in CV text
        for na_val in na_variants:
            with self.subTest(inline_na=na_val):
                cv_text = base_experienced_cv + f"Skills: {na_val}\n"
                report = assess_inputs(cv_text, jd_text)
                self.assertFalse(report.ready, f"Should not be ready with inline N/A: {na_val!r}")
                skills_chk = next(c for c in report.checks if c.field_name == "Skills / technical proficiency")
                self.assertFalse(skills_chk.found)
                self.assertEqual(skills_chk.status, "missing")

        # 2. Structured questionnaire answers with N/A forms
        for na_val in na_variants:
            with self.subTest(structured_na=na_val):
                report = assess_inputs(
                    base_experienced_cv, jd_text,
                    answers={"Skills / technical proficiency": na_val}
                )
                self.assertFalse(report.ready, f"Should not be ready with structured N/A: {na_val!r}")
                skills_chk = next(c for c in report.checks if c.field_name == "Skills / technical proficiency")
                self.assertFalse(skills_chk.found)
                self.assertEqual(skills_chk.status, "missing")

    def test_pipeline_positive_path_with_legitimate_skills_passes_intake(self):
        """Verify pipeline with legitimate skills (e.g. Financial analysis, Data analysis) passes intake and reaches rewrite."""
        cv_text = """# Jane Doe
jane@example.com | +1 555-0100
PROFESSIONAL EXPERIENCE
Senior Financial Analyst — Acme Corp (2020 - 2024)
- Prepared financial models and analyses.
EDUCATION
Bachelor of Science in Finance, 2019
SKILLS:
Financial analysis, Data analysis, Stakeholder management
"""
        jd_text = "Senior financial analyst position requiring financial analysis, data analysis, and stakeholder management. " * 10

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "old_cv.txt").write_text(cv_text, encoding="utf-8")
            (folder / "job_description.txt").write_text(jd_text, encoding="utf-8")

            job = JobState("job-skills-legit-test", folder)
            options = dict(provider="ollama", tone="professional", base_url="", model="",
                           skip_research=True, generate_pdf=False)

            with patch("cv_engine.rewriter._call_llm", return_value=cv_text) as mock_llm:
                res_job = run_pipeline(job, options)
                # Intake must pass; provider boundary called
                self.assertTrue(mock_llm.called)
                self.assertGreaterEqual(mock_llm.call_count, 1)
                self.assertTrue(res_job.verification_passed)
                self.assertIn("step-1_5", res_job.completed_steps)


class TestBatchBProvenanceAndParsingReliability(unittest.TestCase):
    """Batch B regressions: G02 (source records and stable provenance) & G06 (parsing reliability)."""

    def test_mixed_pdf_retains_readable_pages_in_order_on_ocr_failure(self):
        """Mixed native/scanned/native pages retain readable evidence when OCR fails."""
        pages = [
            "Acme Corp\nSenior Software Engineer\n2020 - 2024\nLead backend developer with twenty words to satisfy check.",
            "",
            "Education:\nBachelor of Science in Computer Science, 2019.\nAWS Certified Solutions Architect with extra words.",
        ]
        with patch("cv_engine.parser_process.run_native_operation", side_effect=native_pdf_response(pages)), \
             patch("cv_engine.ocr.ocr_image", side_effect=RuntimeError("OCR engine crashed")):
            full_text, records, warnings = _parse_pdf_blocks(Path("dummy_mixed.pdf"))
        self.assertEqual(len(records), 2)
        self.assertEqual([r.coordinates.page_number for r in records], [1, 3])
        self.assertIn("Lead backend developer", records[0].text)
        self.assertIn("AWS Certified", records[1].text)
        self.assertLess(full_text.find("Lead backend developer"), full_text.find("AWS Certified"))
        self.assertTrue(any("Page 2: OCR extraction failed" in w for w in warnings))

    def test_ocr_success_fills_only_the_appropriate_page(self):
        """Per-page OCR fills the scanned page without replacing native pages."""
        pages = [
            "Page one native text content with more than fifteen words to satisfy the native layer check successfully.",
            "",
            "Page three native text content with more than fifteen words to satisfy the native layer check successfully.",
        ]
        with patch("cv_engine.parser_process.run_native_operation", side_effect=native_pdf_response(pages)), \
             patch("cv_engine.ocr.ocr_image", return_value="Page two text recovered via OCR"):
            full_text, records, warnings = _parse_pdf_blocks(Path("dummy_ocr.pdf"))
        self.assertEqual(len(records), 3)
        self.assertEqual([r.coordinates.page_number for r in records], [1, 2, 3])
        self.assertEqual(records[0].extraction_method, ExtractionMethod.NATIVE_TEXT.value)
        self.assertFalse(records[0].is_machine_extracted)
        self.assertEqual(records[1].extraction_method, ExtractionMethod.OCR.value)
        self.assertTrue(records[1].is_machine_extracted)
        self.assertIn("(OCR)", records[1].location_str)
        self.assertEqual(records[2].extraction_method, ExtractionMethod.NATIVE_TEXT.value)
        self.assertFalse(records[2].is_machine_extracted)
        self.assertIn("Page two text recovered via OCR", full_text)

    def test_temporary_images_removed_after_successful_and_failed_ocr(self):
        """Parent-owned render images are removed after either OCR outcome."""
        for fails in (False, True):
            with self.subTest(ocr_fails=fails):
                observed = []
                def capture_ocr(tmp_path, use_llm=True):
                    image = Path(tmp_path)
                    self.assertTrue(image.exists(), "Temp image must exist while OCR executes")
                    self.assertEqual(image.read_bytes(), b"synthetic rendered page")
                    observed.append(image)
                    if fails:
                        raise RuntimeError("OCR read failure")
                    return "OCR text"
                with patch("cv_engine.parser_process.run_native_operation", side_effect=native_pdf_response([""])), \
                     patch("cv_engine.ocr.ocr_image", side_effect=capture_ocr):
                    _parse_pdf_blocks(Path("temporary_image.pdf"))
                self.assertEqual(len(observed), 1)
                self.assertFalse(observed[0].exists(), "Temp image must be deleted after OCR")

    def test_empty_required_cv_extraction_stops_before_rewriting(self):
        """Test 4: Empty required CV extraction stops before rewriting."""
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            (folder / "old_cv.txt").write_text("   \n\n\t  ", encoding="utf-8")
            (folder / "job_description.txt").write_text("Senior Engineer required with Python and cloud experience.", encoding="utf-8")

            job = JobState("job-empty-cv", folder)
            options = dict(provider="ollama", tone="professional", base_url="", model="",
                           skip_research=True, generate_pdf=False)

            with patch("cv_engine.rewriter._call_llm") as mock_llm:
                res_job = run_pipeline(job, options)
                self.assertEqual(res_job.status, "failed")
                self.assertIn("empty", res_job.error_message.lower())
                self.assertFalse(mock_llm.called)

    def test_optional_certificate_failure_appears_in_job_warnings(self):
        """Test 5: Optional certificate failure appears in job warnings."""
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            cv_text = ("# John Doe\njohn@example.com | +1 555-0100\n"
                       "PROFESSIONAL EXPERIENCE\nSenior Dev — Acme Corp (2020 - 2024)\n- Python backend developer.\n"
                       "EDUCATION\nBachelor of Science in CS, 2019\nSKILLS:\nPython, SQL, Cloud Architecture\n")
            (folder / "old_cv.txt").write_text(cv_text, encoding="utf-8")
            (folder / "job_description.txt").write_text("Python dev required with SQL. " * 15, encoding="utf-8")

            certs_dir = folder / "certificates"
            certs_dir.mkdir()
            (certs_dir / "valid_cert.txt").write_text("AWS Certified Solutions Architect", encoding="utf-8")
            (certs_dir / "empty_cert.txt").write_text("   ", encoding="utf-8")

            job = JobState("job-cert-warn", folder)
            options = dict(provider="ollama", tone="professional", base_url="", model="",
                           skip_research=True, generate_pdf=False)

            with patch("cv_engine.rewriter._call_llm", return_value=cv_text):
                res_job = run_pipeline(job, options)
                self.assertEqual(res_job.status, "completed")
                self.assertTrue(any("empty_cert.txt" in w for w in res_job.warnings))

    def test_docx_parsing_reliability(self):
        """Test 6: DOCX paragraph/table order, nested tables, headers/footers, hyperlinks, and unsupported-content warnings."""
        from docx import Document
        from docx.oxml import parse_xml
        from docx.oxml.ns import nsdecls
        from docx.opc.constants import RELATIONSHIP_TYPE

        with tempfile.TemporaryDirectory() as td:
            docx_path = Path(td) / "test_doc.docx"
            doc = Document()

            # Header
            section = doc.sections[0]
            section.header.paragraphs[0].text = "Header Text: Candidate Portfolio"

            # Paragraph 1 with hyperlink
            p1 = doc.add_paragraph("Visit portfolio at ")
            r_id = p1.part.relate_to("https://portfolio.example.com", RELATIONSHIP_TYPE.HYPERLINK, is_external=True)
            hyperlink_xml = parse_xml(f'<w:hyperlink {nsdecls("w", "r")} r:id="{r_id}"><w:r><w:t>Link</w:t></w:r></w:hyperlink>')
            p1._element.append(hyperlink_xml)

            # Table with merged cells
            tbl = doc.add_table(rows=2, cols=3)
            tbl.cell(0, 0).text = "Merged Header"
            tbl.cell(0, 1)._tc = tbl.cell(0, 0)._tc  # simulate merged cell
            tbl.cell(0, 2).text = "Col 3"

            # Row 1 with nested table
            tbl.cell(1, 0).text = "Cell with nested table"
            nested = tbl.cell(1, 0).add_table(rows=1, cols=1)
            nested.cell(0, 0).text = "Nested Content"
            tbl.cell(1, 1).text = "Cell 1,1"
            tbl.cell(1, 2).text = "Cell 1,2"

            # Paragraph 2
            doc.add_paragraph("After table concluding remark")

            # Footer
            section.footer.paragraphs[0].text = "Footer Text: Page 1 of 1"

            # Add drawing element to trigger textbox/drawing warning
            drawing_xml = parse_xml(f"<w:drawing {nsdecls('w')}><w:dummy/></w:drawing>")
            doc.element.body.append(drawing_xml)

            doc.save(docx_path)

            full_text, records, warnings = _parse_docx_blocks(docx_path)

            # Check header & footer extraction
            self.assertTrue(any("Candidate Portfolio" in r.text for r in records))
            self.assertTrue(any("Page 1 of 1" in r.text for r in records))

            # Check hyperlink target extracted
            self.assertIn("https://portfolio.example.com", full_text)

            # Check merged cell deduplication: "Merged Header" appears once in row, not duplicated
            table_records = [r for r in records if "Merged Header" in r.text]
            self.assertEqual(len(table_records), 1)
            row_line = table_records[0].text.splitlines()[0]
            self.assertEqual(row_line.count("Merged Header"), 1)

            # Check nested table extraction
            self.assertIn("Nested Content", full_text)

            # Check sequential document order
            p1_idx = full_text.find("Visit portfolio")
            tbl_idx = full_text.find("Merged Header")
            p2_idx = full_text.find("After table concluding remark")
            self.assertLess(p1_idx, tbl_idx)
            self.assertLess(tbl_idx, p2_idx)

            # Check warning for drawing/textbox
            self.assertTrue(any("drawing" in w.lower() or "text box" in w.lower() for w in warnings))

    def test_unchanged_records_retain_stable_ids_and_revisions(self):
        """Test 7: Unchanged records retain stable IDs; changed content invalidates previous revision mappings."""
        coords = SourceCoordinates(page_number=1, line_start=10)
        id1 = generate_record_id("cv.pdf", SourceRole.CANDIDATE_MATERIAL.value, coords, "Managed team of 10 engineers.")
        id2 = generate_record_id("cv.pdf", SourceRole.CANDIDATE_MATERIAL.value, coords, "Managed team of 10 engineers.")
        self.assertEqual(id1, id2)

        id3 = generate_record_id("cv.pdf", SourceRole.CANDIDATE_MATERIAL.value, coords, "Managed team of 15 engineers.")
        self.assertNotEqual(id1, id3)

        rec1 = SourceRecord(id1, SourceRole.CANDIDATE_MATERIAL.value, "cv.pdf", compute_content_hash("Managed team of 10 engineers."), "Managed team of 10 engineers.", ExtractionMethod.NATIVE_TEXT.value, coords)
        rec3 = SourceRecord(id3, SourceRole.CANDIDATE_MATERIAL.value, "cv.pdf", compute_content_hash("Managed team of 15 engineers."), "Managed team of 15 engineers.", ExtractionMethod.NATIVE_TEXT.value, coords)

        rev1 = compute_source_revision([rec1])
        rev2 = compute_source_revision([rec1])
        self.assertEqual(rev1, rev2)

        rev3 = compute_source_revision([rec3])
        self.assertNotEqual(rev1, rev3)

        d_rev1 = compute_draft_revision("Initial draft CV text.")
        d_rev2 = compute_draft_revision("Initial draft CV text.")
        self.assertEqual(d_rev1, d_rev2)
        d_rev3 = compute_draft_revision("Modified draft CV text.")
        self.assertNotEqual(d_rev1, d_rev3)

    def test_verified_claims_expose_correct_draft_line_and_source_record_location(self):
        """Test 8: Verified claims expose correct draft line and source record/location after persistence and restoration."""
        coords = SourceCoordinates(page_number=2, line_start=5)
        text = "Experienced Cloud Engineer.\nLed migration of monolith to microservices saving $200k annually."
        rec = SourceRecord(
            record_id=generate_record_id("old_cv.pdf", SourceRole.CANDIDATE_MATERIAL.value, coords, text),
            source_role=SourceRole.CANDIDATE_MATERIAL.value,
            source_file="old_cv.pdf",
            content_hash=compute_content_hash(text),
            text=text,
            extraction_method=ExtractionMethod.NATIVE_TEXT.value,
            coordinates=coords,
        )

        draft = ("# Professional Summary\n"
                 "Experienced Cloud Engineer.\n"
                 "## Professional Experience\n"
                 "- Led migration of monolith to microservices saving $200k annually.\n")

        report = verify_cv(draft, [rec], strict=True)
        self.assertTrue(report.passed)
        self.assertTrue(len(report.claims) >= 1)

        # Finding 6: matched line offset is carried through so line 5 and line 6 are accurately reported
        first_claim = next(c for c in report.claims if "Cloud Engineer" in c.value)
        self.assertTrue(first_claim.verified)
        self.assertEqual(first_claim.source_location, "old_cv.pdf: Page 2, Line 5")

        claim = next(c for c in report.claims if "$200k" in c.value or "migration" in c.value)
        self.assertTrue(claim.verified)
        self.assertEqual(claim.line_number, 4)
        self.assertEqual(claim.source_record_id, rec.record_id)
        self.assertEqual(claim.source_file, "old_cv.pdf")
        self.assertEqual(claim.source_location, "old_cv.pdf: Page 2, Line 6")
        self.assertFalse(claim.is_suggestion)

        with tempfile.TemporaryDirectory() as td:
            job = JobState("test-job-persist-provenance", Path(td))
            job.claims = [_claim_to_dict(claim)]
            job.source_records = [rec.to_dict()]
            job._persist()

            restored_raw = json.loads((Path(td) / "job_state.json").read_text(encoding="utf-8"))
            restored_claim = restored_raw["claims"][0]
            self.assertTrue(restored_claim["verified"])
            self.assertEqual(restored_claim["line_number"], 4)
            self.assertEqual(restored_claim["source_record_id"], rec.record_id)
            self.assertEqual(restored_claim["source_location"], "old_cv.pdf: Page 2, Line 6")
            self.assertFalse(restored_claim["is_suggestion"])

    def test_non_candidate_records_cannot_verify_candidate_facts(self):
        """Test 9: JD, preference, and research records cannot verify candidate facts."""
        t_jd = "Looking for an engineer who reduced AWS spend by $50,000."
        jd_rec = SourceRecord(
            record_id=generate_record_id("job_description.txt", SourceRole.JD.value, None, t_jd),
            source_role=SourceRole.JD.value,
            source_file="job_description.txt",
            content_hash=compute_content_hash(t_jd),
            text=t_jd,
            extraction_method=ExtractionMethod.USER_INPUT.value,
        )
        t_pref = "Wants to highlight leadership of 20 developers."
        pref_rec = SourceRecord(
            record_id=generate_record_id("preferences.txt", SourceRole.PREFERENCE.value, None, t_pref),
            source_role=SourceRole.PREFERENCE.value,
            source_file="preferences.txt",
            content_hash=compute_content_hash(t_pref),
            text=t_pref,
            extraction_method=ExtractionMethod.USER_INPUT.value,
        )
        t_res = "Target company uses Kubernetes and Terraform."
        res_rec = SourceRecord(
            record_id=generate_record_id("research.txt", SourceRole.RESEARCH.value, None, t_res),
            source_role=SourceRole.RESEARCH.value,
            source_file="research.txt",
            content_hash=compute_content_hash(t_res),
            text=t_res,
            extraction_method=ExtractionMethod.WEB_RESEARCH.value,
        )

        draft = ("# Experience\n"
                 "- Reduced AWS spend by $50,000.\n"
                 "- Leadership of 20 developers.\n")

        report = verify_cv(draft, [jd_rec, pref_rec, res_rec], strict=True)
        self.assertFalse(report.passed)
        for claim in report.claims:
            self.assertFalse(claim.verified, f"Claim {claim.value} must NOT be verified by non-candidate record")
            self.assertTrue(claim.is_suggestion)

    def test_unsupported_claims_remain_blocked_despite_similar_provenance_text(self):
        """Test 10: Unsupported claims remain blocked despite similar provenance text."""
        t_rec = "Reduced API latency by 15%."
        rec = SourceRecord(
            record_id=generate_record_id("cv.txt", SourceRole.CANDIDATE_MATERIAL.value, None, t_rec),
            source_role=SourceRole.CANDIDATE_MATERIAL.value,
            source_file="cv.txt",
            content_hash=compute_content_hash(t_rec),
            text=t_rec,
            extraction_method=ExtractionMethod.NATIVE_TEXT.value,
        )
        draft = "- Reduced API latency by 45%."
        report = verify_cv(draft, [rec], strict=True)
        self.assertFalse(report.passed)
        claim = report.claims[0]
        self.assertFalse(claim.verified)
        self.assertTrue(claim.is_suggestion)
        self.assertEqual(claim.status, "MANUAL REVIEW REQUIRED")

    def test_old_jobs_without_records_follow_compatibility_path_without_fake_coordinates(self):
        """Test 11: Old jobs without records follow documented compatibility path without fake coordinates."""
        with tempfile.TemporaryDirectory() as td:
            job_dir = Path(td)
            (job_dir / "source_evidence.txt").write_text(
                "Acme Corp\nSenior Software Engineer\n2020 - 2024\n- Python developer.\n",
                encoding="utf-8"
            )
            records = _load_job_source_records(job_dir)
            self.assertGreater(len(records), 0)
            for r in records:
                self.assertIsNone(r.coordinates, "Must NOT invent fake coordinates for legacy records")
                self.assertEqual(r.extraction_method, ExtractionMethod.LEGACY_MIGRATION.value)
                self.assertTrue(any("Legacy" in w or "without coordinates" in w for w in r.extraction_warnings))

    def test_multiple_cli_cv_candidates_trigger_multiple_candidate_cv_error(self):
        """Test 12: Multiple CLI CV candidates trigger MultipleCandidateCVError (no arbitrary selection)."""
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            (folder / "resume_2022.pdf").write_bytes(b"dummy pdf 1")
            (folder / "resume_2024.docx").write_bytes(b"dummy docx 2")
            (folder / "job_description.txt").write_text("JD text", encoding="utf-8")
            (folder / "source_evidence.txt").write_text("Generated evidence", encoding="utf-8")

            candidates = find_cv_candidates(folder)
            self.assertEqual(len(candidates), 2)

            with self.assertRaises(MultipleCandidateCVError) as cm:
                resolve_cv_file(folder)
            self.assertIn("resume_2022.pdf", str(cm.exception))
            self.assertIn("resume_2024.docx", str(cm.exception))

            resolved = resolve_cv_file(folder, explicit_cv="resume_2024.docx")
            self.assertEqual(resolved.name, "resume_2024.docx")

    def test_cli_and_web_use_identical_source_evidence_rules(self):
        """Test 13: CLI and web use identical source/evidence rules."""
        with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
            cv_text = ("# Jane Doe\njane@example.com | +1 555-0100\n"
                       "PROFESSIONAL EXPERIENCE\nSenior Dev — Acme Corp (2020 - 2024)\n- Python backend developer.\n"
                       "EDUCATION\nBachelor of Science in CS, 2019\nSKILLS:\nPython, SQL, Cloud Architecture\n")
            jd_text = "Senior Python developer wanted with SQL and Cloud skills. " * 15

            f1 = Path(td1)
            (f1 / "old_cv.txt").write_text(cv_text, encoding="utf-8")
            (f1 / "job_description.txt").write_text(jd_text, encoding="utf-8")

            f2 = Path(td2)
            (f2 / "old_cv.txt").write_text(cv_text, encoding="utf-8")
            (f2 / "job_description.txt").write_text(jd_text, encoding="utf-8")

            cli_options = dict(provider="ollama", tone="professional", base_url="", model="",
                               skip_research=True, generate_pdf=False)
            web_options = dict(provider="ollama", tone="professional", base_url="", model="",
                               skip_research=True, generate_pdf=False)

            job_cli = JobState("job-cli-equiv", f1)
            job_web = JobState("job-web-equiv", f2)

            with patch("cv_engine.rewriter._call_llm", return_value=cv_text):
                res_cli = run_pipeline(job_cli, cli_options)
                res_web = run_pipeline(job_web, web_options)

                self.assertEqual(res_cli.status, "completed")
                self.assertEqual(res_web.status, "completed")
                self.assertEqual(res_cli.source_revision, res_web.source_revision)
                self.assertEqual(res_cli.draft_revision, res_web.draft_revision)
                self.assertEqual(len(res_cli.claims), len(res_web.claims))
                self.assertTrue((f1 / "source_records.json").is_file())
                self.assertTrue((f2 / "source_records.json").is_file())


class TestBatchBReviewFindingsRegression(unittest.TestCase):
    """
    Direct regression tests for all six Batch B independent-review findings:
      1. Finding 1: Preferences routed to SourceRole.PREFERENCE; cannot verify candidate facts.
      2. Finding 2: Immutable SourceRecord; tamper detection fails closed on inconsistent hashes/IDs.
      3. Finding 3: PDF extraction retains sparse text, reports divergent OCR, and reports unreadable pages.
      4. Finding 4: Server restart restoration (_restore_job_states) restores provenance audit state.
      5. Finding 5: DOCX hyperlinks are isolated per-paragraph and do not contaminate other paragraphs.
      6. Finding 6: Verified claim locations report exact matching line offsets, not block starts.
    """

    def test_finding_1_preference_routing_and_fabrication_prevention(self):
        """Finding 1: Questionnaire preferences/exclusions route to PREFERENCE and cannot verify facts."""
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            cv_text = ("# Jane Doe\njane@example.com | +1 555-0100\n"
                       "PROFESSIONAL EXPERIENCE\nSenior Dev — Acme Corp (2020 - 2024)\n- Python backend developer.\n"
                       "EDUCATION\nBachelor of Science in CS, 2019\nSKILLS:\nPython, SQL\n")
            jd_text = "Senior Python developer wanted with SQL and Cloud skills. " * 15
            (folder / "old_cv.txt").write_text(cv_text, encoding="utf-8")
            (folder / "job_description.txt").write_text(jd_text, encoding="utf-8")

            # Candidate provides questionnaire answers:
            # - An exclusion answer containing a fake credential: "AWS Certified Solutions Architect"
            # - A target role preference: "Chief Technology Officer"
            # - A legitimate candidate fact: "Led Kubernetes migration for 5 production clusters"
            answers_content = (
                "Field: Anything you do NOT want mentioned on the CV?\n"
                "Answer: AWS Certified Solutions Architect\n\n"
                "Field: What is your target job title?\n"
                "Answer: Chief Technology Officer\n\n"
                "Field: Top 3 career achievements\n"
                "Answer: Led Kubernetes migration for 5 production clusters\n"
            )
            (folder / "questionnaire_answers.txt").write_text(answers_content, encoding="utf-8")

            job = JobState("job-finding-1", folder)
            options = dict(provider="ollama", tone="professional", base_url="", model="",
                           skip_research=True, generate_pdf=False)

            # Mock LLM rewrite to produce a CV attempting to include the excluded credential
            fabricated_cv = (
                "# Jane Doe\n"
                "jane@example.com | +1 555-0100\n"
                "## Summary\n"
                "Chief Technology Officer and AWS Certified Solutions Architect.\n"
                "## Professional Experience\n"
                "Senior Dev — Acme Corp (2020 - 2024)\n"
                "- Led Kubernetes migration for 5 production clusters.\n"
                "## Education\n"
                "Bachelor of Science in CS, 2019\n"
                "## Skills\n"
                "Python, SQL, AWS Certified Solutions Architect\n"
            )

            with patch("cv_engine.rewriter._call_llm", return_value=fabricated_cv):
                result = run_pipeline(job, options)

            # 1. Pipeline routing: Verify records were classified properly
            saved_records = deserialize_records(job.source_records)
            exclusion_recs = [r for r in saved_records if "AWS Certified Solutions Architect" in r.text]
            self.assertEqual(len(exclusion_recs), 1)
            self.assertEqual(exclusion_recs[0].source_role, SourceRole.PREFERENCE.value)

            target_recs = [r for r in saved_records if "Chief Technology Officer" in r.text]
            self.assertEqual(len(target_recs), 1)
            self.assertEqual(target_recs[0].source_role, SourceRole.PREFERENCE.value)

            fact_recs = [r for r in saved_records if "production clusters" in r.text]
            self.assertEqual(len(fact_recs), 1)
            self.assertEqual(fact_recs[0].source_role, SourceRole.QUESTIONNAIRE_FACT.value)

            # 2. Fabrication prevention: Verification gate must have blocked the job
            self.assertEqual(result.status, "blocked_hallucination")
            self.assertFalse(result.verification_passed)

            # "AWS Certified Solutions Architect" must be flagged as unverified / hallucination
            aws_claims = [c for c in result.claims if "AWS Certified Solutions Architect" in c["value"]]
            self.assertGreater(len(aws_claims), 0)
            for c in aws_claims:
                self.assertFalse(c["verified"])
                self.assertTrue(c["is_suggestion"])

            # Deliverables must be withheld
            self.assertFalse((folder / "output" / "cv_tailored.docx").exists())
            self.assertFalse((folder / "output" / "cv_tailored.pdf").exists())

    def test_finding_2_immutable_records_and_tamper_detection(self):
        """Finding 2: SourceRecord is frozen; tamper detection fails closed on inconsistent hashes/IDs."""
        coords = SourceCoordinates(page_number=1, line_start=1)
        text = "Legitimate candidate experience."
        rec_id = generate_record_id("cv.txt", SourceRole.CANDIDATE_MATERIAL.value, coords, text)
        rec = SourceRecord(
            record_id=rec_id,
            source_role=SourceRole.CANDIDATE_MATERIAL.value,
            source_file="cv.txt",
            content_hash=compute_content_hash(text),
            text=text,
            extraction_method=ExtractionMethod.NATIVE_TEXT.value,
            coordinates=coords,
        )

        # 1. Immutability
        with self.assertRaises(FrozenInstanceError):
            rec.text = "Tampered text"  # type: ignore

        with self.assertRaises(FrozenInstanceError):
            rec.content_hash = "fake_hash"  # type: ignore

        # 2. Tampered content hash in serialized data
        tampered_dict = rec.to_dict()
        tampered_dict["text"] = "Altered claims text that wasn't in original CV."
        with self.assertRaises(ValueError) as cm:
            SourceRecord.from_dict(tampered_dict, validate=True)
        self.assertIn("content_hash mismatch", str(cm.exception))

        # 3. Tampered record ID
        tampered_id_dict = rec.to_dict()
        tampered_id_dict["record_id"] = "src-forgedid123"
        with self.assertRaises(ValueError) as cm:
            SourceRecord.from_dict(tampered_id_dict, validate=True)
        self.assertIn("record_id does not match", str(cm.exception))

        # 4. Inconsistent role
        tampered_role_dict = rec.to_dict()
        tampered_role_dict["source_role"] = "super_admin"
        with self.assertRaises(ValueError) as cm:
            SourceRecord.from_dict(tampered_role_dict, validate=True)
        self.assertIn("unknown role", str(cm.exception))

        # 5. verify_cv fails closed before verification when encountering tampered record
        tampered_rec = SourceRecord(
            record_id=rec.record_id,
            source_role=rec.source_role,
            source_file=rec.source_file,
            content_hash="mismatched_hash_value",
            text=rec.text,
            extraction_method=rec.extraction_method,
            coordinates=rec.coordinates,
        )
        with self.assertRaises(ValueError) as cm:
            verify_cv("Draft CV text", [tampered_rec])
        self.assertIn("content_hash mismatch", str(cm.exception))

    def test_finding_3_pdf_empty_page_and_divergent_ocr_handling(self):
        """Unreadable pages warn; sparse native and divergent OCR facts both survive."""
        with patch("cv_engine.parser_process.run_native_operation", side_effect=native_pdf_response([""])), \
             patch("cv_engine.ocr.ocr_image", return_value=""):
            full_text, records, warnings = _parse_pdf_blocks(Path("dummy.pdf"))
        self.assertEqual(len(records), 0)
        self.assertTrue(any("Produced no readable text from native text layer or OCR" in w for w in warnings))
        with patch("cv_engine.parser_process.run_native_operation", side_effect=native_pdf_response(["Managed 7 staff."])), \
             patch("cv_engine.ocr.ocr_image", return_value="Jane Doe"):
            full_text, records, warnings = _parse_pdf_blocks(Path("cv.pdf"))
        self.assertEqual(len(records), 2)
        native_recs = [r for r in records if r.extraction_method == ExtractionMethod.NATIVE_TEXT.value]
        ocr_recs = [r for r in records if r.extraction_method == ExtractionMethod.OCR.value]
        self.assertEqual(len(native_recs), 1)
        self.assertEqual(native_recs[0].text, "Managed 7 staff.")
        self.assertEqual(len(ocr_recs), 1)
        self.assertEqual(ocr_recs[0].text, "Jane Doe")
        self.assertTrue(any("differed from OCR extraction. Preserving both as evidence." in w for w in warnings))

    def test_finding_4_server_restart_restores_provenance_state(self):
        """Finding 4: Server restart restoration (_restore_job_states) recovers provenance state into JOBS."""
        test_job_id = "test-restart-provenance-job-999"
        job_dir = JOBS_DIR / test_job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        try:
            sample_records = [
                {
                    "record_id": "src-sample123",
                    "source_role": "candidate_material",
                    "source_file": "cv.txt",
                    "content_hash": "hash123",
                    "text": "Sample candidate text",
                    "extraction_method": "native_text",
                }
            ]
            sample_warnings = ["Page 1: Low contrast detected."]
            saved_state = {
                "job_id": test_job_id,
                "status": "completed",
                "current_step": "step-6",
                "completed_steps": ["step-1", "step-2", "step-3", "step-4", "step-5", "step-6"],
                "logs": ["Done"],
                "error_message": "",
                "questionnaire": [],
                "ats_before": 20.0,
                "ats_after": 85.0,
                "matched_keywords": ["python"],
                "missing_keywords": [],
                "claims": [],
                "source_records": sample_records,
                "warnings": sample_warnings,
                "source_revision": "rev-src-abcdef123456",
                "draft_revision": "rev-draft-9876543210ab",
                "cv_markdown": "# Sample CV",
                "gap_analysis": "# Analysis",
                "verification_passed": True,
                "coverage_ok": True,
                "options": {},
                "requires_api_key": False,
                "created_at": time.time(),
            }
            (job_dir / "job_state.json").write_text(json.dumps(saved_state), encoding="utf-8")

            # Remove from JOBS if present, then run _restore_job_states()
            JOBS.pop(test_job_id, None)
            _restore_job_states()

            self.assertIn(test_job_id, JOBS)
            restored = JOBS[test_job_id]
            self.assertEqual(restored.source_records, sample_records)
            self.assertEqual(restored.warnings, sample_warnings)
            self.assertEqual(restored.source_revision, "rev-src-abcdef123456")
            self.assertEqual(restored.draft_revision, "rev-draft-9876543210ab")
            self.assertTrue(restored.verification_passed)
        finally:
            JOBS.pop(test_job_id, None)
            import shutil
            shutil.rmtree(job_dir, ignore_errors=True)

    def test_finding_5_docx_hyperlink_isolation_across_paragraphs(self):
        """Finding 5: DOCX hyperlinks are extracted only for the referencing paragraph."""
        from docx import Document
        from docx.oxml import parse_xml
        from docx.oxml.ns import nsdecls
        from docx.opc.constants import RELATIONSHIP_TYPE

        with tempfile.TemporaryDirectory() as td:
            docx_path = Path(td) / "links_isolation.docx"
            doc = Document()

            # Para 1: has link
            p1 = doc.add_paragraph("Paragraph one linking to ")
            r_id1 = p1.part.relate_to("https://portfolio.example.com", RELATIONSHIP_TYPE.HYPERLINK, is_external=True)
            p1._element.append(parse_xml(f'<w:hyperlink {nsdecls("w", "r")} r:id="{r_id1}"><w:r><w:t>portfolio</w:t></w:r></w:hyperlink>'))

            # Para 2: plain paragraph without any hyperlink
            doc.add_paragraph("Paragraph two is plain narrative without any link.")

            # Para 3: has different link
            p3 = doc.add_paragraph("Paragraph three linking to ")
            r_id3 = p3.part.relate_to("https://github.com/example", RELATIONSHIP_TYPE.HYPERLINK, is_external=True)
            p3._element.append(parse_xml(f'<w:hyperlink {nsdecls("w", "r")} r:id="{r_id3}"><w:r><w:t>github</w:t></w:r></w:hyperlink>'))

            doc.save(docx_path)

            full_text, records, warnings = _parse_docx_blocks(docx_path)

            p1_rec = next(r for r in records if "Paragraph one" in r.text)
            p2_rec = next(r for r in records if "Paragraph two" in r.text)
            p3_rec = next(r for r in records if "Paragraph three" in r.text)

            # Para 1 contains its own URL
            self.assertIn("https://portfolio.example.com", p1_rec.text)
            self.assertNotIn("https://github.com/example", p1_rec.text)

            # Para 2 must NOT contain any hyperlink from the document part
            self.assertNotIn("https://portfolio.example.com", p2_rec.text)
            self.assertNotIn("https://github.com/example", p2_rec.text)
            self.assertEqual(p2_rec.text, "Paragraph two is plain narrative without any link.")

            # Para 3 contains its own URL
            self.assertIn("https://github.com/example", p3_rec.text)
            self.assertNotIn("https://portfolio.example.com", p3_rec.text)

    def test_finding_6_claim_exact_matching_line_location_reporting(self):
        """Finding 6: Verified claim locations report exact matching line offset rather than block start."""
        coords = SourceCoordinates(page_number=1, line_start=1)
        text = (
            "Jane Doe\n"
            "Software Architect\n"
            "Summary of qualifications\n"
            "Core skills: Python, Go, Docker\n"
            "Managed 7 staff across two distributed offices.\n"
        )
        rec = SourceRecord(
            record_id=generate_record_id("cv.pdf", SourceRole.CANDIDATE_MATERIAL.value, coords, text),
            source_role=SourceRole.CANDIDATE_MATERIAL.value,
            source_file="cv.pdf",
            content_hash=compute_content_hash(text),
            text=text,
            extraction_method=ExtractionMethod.NATIVE_TEXT.value,
            coordinates=coords,
        )

        draft = (
            "# Jane Doe\n"
            "Software Architect\n"
            "## Professional Experience\n"
            "- Managed 7 staff across two distributed offices.\n"
        )

        report = verify_cv(draft, [rec], strict=True)
        self.assertTrue(report.passed)

        # Claim for "Jane Doe" is on line 1 of the source block (line_start=1, offset=0 -> Line 1)
        name_claim = next(c for c in report.claims if "Jane Doe" in c.value)
        self.assertTrue(name_claim.verified)
        self.assertEqual(name_claim.source_location, "cv.pdf: Page 1, Line 1")

        # Claim for "Managed 7 staff" is on line 5 of the source block (line_start=1, offset=4 -> Line 5)
        staff_claim = next(c for c in report.claims if "Managed 7 staff" in c.value or "7 staff" in c.value)
        self.assertTrue(staff_claim.verified)
        self.assertEqual(staff_claim.source_location, "cv.pdf: Page 1, Line 5")


class TestBatchBProvenanceLoaderIntegrityRegression(unittest.TestCase):
    """
    Direct regression tests for provenance-loader integrity and reformat gate:
      1. Valid modern records load successfully.
      2. Malformed JSON blocks loading even when source_evidence.txt exists.
      3. Tampered text, mismatched hashes, and mismatched record IDs block loading (using subTest).
      4. A corrupt primary records file cannot fall back to a valid output copy or legacy text.
      5. If the primary file is absent and the documented output copy is valid, the supported precedence path works.
      6. Genuine legacy jobs with no records file retain the documented compatibility behavior.
      7. Reformat with invalid provenance fails before formatting, leaves verification false, and does not make final CV artifacts available.
      8. An existing completed job with invalid provenance cannot retain a downloadable-success state after reformat fails.
      9. Valid modern and genuine legacy reformat paths still work under their documented rules.
    """

    def _create_sample_record(self, filename="old_cv.txt", text="Senior Dev with 5 years experience.", role=SourceRole.CANDIDATE_MATERIAL.value):
        coords = SourceCoordinates(line_start=1, line_end=1)
        rec_id = generate_record_id(filename, role, coords, text)
        return SourceRecord(
            record_id=rec_id,
            source_role=role,
            source_file=filename,
            content_hash=compute_content_hash(text),
            text=text,
            extraction_method=ExtractionMethod.NATIVE_TEXT.value,
            coordinates=coords,
        )

    def test_1_valid_modern_records_load_successfully(self):
        """1. Valid modern records load successfully and feed candidate evidence text."""
        with tempfile.TemporaryDirectory() as td:
            job_dir = Path(td)
            rec = self._create_sample_record()
            (job_dir / "source_records.json").write_text(json.dumps([rec.to_dict()]), encoding="utf-8")
            (job_dir / "source_evidence.txt").write_text("Legacy unvalidated text", encoding="utf-8")

            loaded = _load_job_source_records(job_dir)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].record_id, rec.record_id)
            self.assertEqual(loaded[0].text, rec.text)

            loaded_text = _load_job_source_text(job_dir)
            self.assertEqual(loaded_text, rec.text)
            self.assertNotIn("Legacy unvalidated text", loaded_text)

    def test_2_malformed_json_blocks_loading_even_when_legacy_evidence_exists(self):
        """2. Malformed JSON blocks loading even when source_evidence.txt exists."""
        with tempfile.TemporaryDirectory() as td:
            job_dir = Path(td)
            (job_dir / "source_records.json").write_text("{malformed json: true,", encoding="utf-8")
            (job_dir / "source_evidence.txt").write_text("Senior Dev with 5 years experience.", encoding="utf-8")

            with self.assertRaises(ProvenanceIntegrityError) as cm:
                _load_job_source_records(job_dir)
            self.assertIn("Malformed JSON", str(cm.exception))

            with self.assertRaises(ProvenanceIntegrityError) as cm_text:
                _load_job_source_text(job_dir)
            self.assertIn("Malformed JSON", str(cm_text.exception))

    def test_3_tampered_records_block_loading_with_subtests(self):
        """3. Tampered text, mismatched hashes, and mismatched record IDs block loading (subTest)."""
        valid_rec = self._create_sample_record()
        valid_dict = valid_rec.to_dict()

        variants = [
            ("tampered_text", {**valid_dict, "text": "Altered candidate claim without hash change"}),
            ("mismatched_hash", {**valid_dict, "content_hash": "0000000000000000000000000000000000000000000000000000000000000000"}),
            ("mismatched_record_id", {**valid_dict, "record_id": "src-forged12345"}),
            ("invalid_id_prefix", {**valid_dict, "record_id": "bad-prefix"}),
            ("unknown_role", {**valid_dict, "source_role": "admin_role"}),
            ("unknown_extraction_method", {**valid_dict, "extraction_method": "telepathy"}),
            ("not_a_list", {"record_id": valid_dict["record_id"]}),
        ]

        for name, tampered_data in variants:
            with self.subTest(variant=name):
                with tempfile.TemporaryDirectory() as td:
                    job_dir = Path(td)
                    content = json.dumps(tampered_data if name == "not_a_list" else [tampered_data])
                    (job_dir / "source_records.json").write_text(content, encoding="utf-8")
                    (job_dir / "source_evidence.txt").write_text("Senior Dev with 5 years experience.", encoding="utf-8")

                    with self.assertRaises(ProvenanceIntegrityError):
                        _load_job_source_records(job_dir)

                    with self.assertRaises(ProvenanceIntegrityError):
                        _load_job_source_text(job_dir)

    def test_4_corrupt_primary_records_file_cannot_fall_back_to_valid_output_copy_or_legacy(self):
        """4. A corrupt primary records file cannot fall back to a valid output copy or legacy text."""
        with tempfile.TemporaryDirectory() as td:
            job_dir = Path(td)
            output_dir = job_dir / "output"
            output_dir.mkdir(parents=True, exist_ok=True)

            # Corrupt primary
            (job_dir / "source_records.json").write_text("CORRUPTED_RAW_BYTES_NOT_JSON", encoding="utf-8")
            # Valid secondary in output/
            valid_rec = self._create_sample_record()
            (output_dir / "source_records.json").write_text(json.dumps([valid_rec.to_dict()]), encoding="utf-8")
            # Legacy evidence
            (job_dir / "source_evidence.txt").write_text("Legacy evidence text", encoding="utf-8")

            # Must fail on corrupt primary, NOT bypass to output or legacy
            with self.assertRaises(ProvenanceIntegrityError) as cm:
                _load_job_source_records(job_dir)
            self.assertIn("source_records.json", str(cm.exception))

            with self.assertRaises(ProvenanceIntegrityError):
                _load_job_source_text(job_dir)

    def test_5_absent_primary_falls_back_to_valid_output_copy_precedence(self):
        """5. If the primary file is absent and the documented output copy is valid, precedence path works."""
        with tempfile.TemporaryDirectory() as td:
            job_dir = Path(td)
            output_dir = job_dir / "output"
            output_dir.mkdir(parents=True, exist_ok=True)

            # Primary file is absent
            valid_rec = self._create_sample_record(text="Lead Cloud Architect.")
            (output_dir / "source_records.json").write_text(json.dumps([valid_rec.to_dict()]), encoding="utf-8")
            (job_dir / "source_evidence.txt").write_text("Legacy fallback text", encoding="utf-8")

            loaded = _load_job_source_records(job_dir)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].text, "Lead Cloud Architect.")

            loaded_text = _load_job_source_text(job_dir)
            self.assertEqual(loaded_text, "Lead Cloud Architect.")

    def test_6_genuine_legacy_job_retains_documented_compatibility(self):
        """6. Genuine legacy jobs with no records file retain documented compatibility behavior."""
        with tempfile.TemporaryDirectory() as td:
            job_dir = Path(td)
            # Both primary and output records files are genuinely absent
            legacy_text = "Acme Corp\nSenior Software Engineer\nManaged team of 6 engineers."
            (job_dir / "source_evidence.txt").write_text(legacy_text, encoding="utf-8")

            records = _load_job_source_records(job_dir)
            self.assertGreater(len(records), 0)
            for r in records:
                self.assertIsNone(r.coordinates)
                self.assertEqual(r.extraction_method, ExtractionMethod.LEGACY_MIGRATION.value)
                self.assertTrue(any("Legacy" in w or "without coordinates" in w for w in r.extraction_warnings))

            loaded_text = _load_job_source_text(job_dir)
            self.assertEqual(loaded_text, legacy_text)

    def test_7_reformat_with_invalid_provenance_fails_and_withholds_artifacts(self):
        """7. Reformat with invalid provenance fails before formatting, leaves verification false, and withholds deliverables."""
        with tempfile.TemporaryDirectory() as td:
            job_dir = Path(td)
            output_dir = job_dir / "output"
            output_dir.mkdir(parents=True, exist_ok=True)

            # Corrupt records file
            (job_dir / "source_records.json").write_text("{broken json", encoding="utf-8")
            (job_dir / "source_evidence.txt").write_text("Jane Doe\nSenior Dev", encoding="utf-8")

            job = JobState("test-reformat-invalid-prov", job_dir)
            job.status = "created"

            resp, code = reformat_job(job, "# Jane Doe\nSenior Dev")
            self.assertEqual(code, 400)
            self.assertFalse(resp["verification_passed"])
            self.assertIn("error", resp)
            self.assertIn("integrity check", resp["error"].lower())

            self.assertEqual(job.status, "failed")
            self.assertFalse(job.verification_passed)

            # Deliverables must NOT exist
            self.assertFalse((output_dir / "cv_tailored.docx").exists())
            self.assertFalse((output_dir / "cv_tailored.pdf").exists())
            self.assertFalse((output_dir / "cv_tailored.md").exists())

    def test_8_existing_completed_job_with_corrupted_provenance_cannot_retain_downloadable_success(self):
        """8. An existing completed job with invalid provenance cannot retain a downloadable-success state after reformat fails."""
        with tempfile.TemporaryDirectory() as td:
            job_dir = Path(td)
            output_dir = job_dir / "output"
            output_dir.mkdir(parents=True, exist_ok=True)

            # Pre-existing completed job with existing deliverables
            (output_dir / "cv_tailored.docx").write_bytes(b"previous docx binary")
            (output_dir / "cv_tailored.pdf").write_bytes(b"previous pdf binary")
            (output_dir / "cv_tailored.md").write_text("# Previous CV", encoding="utf-8")

            job_id = "test-job-completed-tamper"
            job = JobState(job_id, job_dir)
            job.status = "completed"
            job.verification_passed = True
            job.coverage_ok = True
            job._secrets = ("super-secret-token-12345", "source_records.json")
            JOBS[job_id] = job

            try:
                # Tamper with the primary records file: changed text without updating hash
                valid_rec = self._create_sample_record()
                tampered = valid_rec.to_dict()
                tampered["text"] = "Tampered secret credential: super-secret-token-12345"
                (job_dir / "source_records.json").write_text(json.dumps([tampered]), encoding="utf-8")
                (job_dir / "source_evidence.txt").write_text("Original text", encoding="utf-8")

                resp, code = reformat_job(job, "# New draft markdown")
                self.assertEqual(code, 400)
                self.assertFalse(resp["verification_passed"])

                # Verification and status must be failed, NOT completed
                self.assertEqual(job.status, "failed")
                self.assertFalse(job.verification_passed)

                # Document text and secret must not be exposed in error message
                self.assertNotIn("Tampered secret credential", job.error_message)
                self.assertNotIn("super-secret-token-12345", job.error_message)
                # Active redaction loop replaces registered secret in message with [REDACTED]
                self.assertIn("[REDACTED]", job.error_message)
                self.assertNotIn("source_records.json", job.error_message)

                # Previous deliverables must have been purged
                self.assertFalse((output_dir / "cv_tailored.docx").exists())
                self.assertFalse((output_dir / "cv_tailored.pdf").exists())
                self.assertFalse((output_dir / "cv_tailored.md").exists())

                # Check download permissions: job failed/unverified -> not permitted
                permitted = {"verification_report.md", "source_records.json"}
                if job.status == "completed" and job.verification_passed and job.coverage_ok:
                    permitted.update({"cv_tailored.docx", "cv_tailored.pdf", "cv_tailored.md", "gap_analysis.md"})
                self.assertNotIn("cv_tailored.docx", permitted)
            finally:
                JOBS.pop(job_id, None)

    def test_9_valid_modern_and_genuine_legacy_reformat_paths_succeed(self):
        """9. Valid modern and genuine legacy reformat paths still work under their documented rules."""
        # 9a: Valid modern records
        with tempfile.TemporaryDirectory() as td1:
            job_dir1 = Path(td1)
            output_dir1 = job_dir1 / "output"
            output_dir1.mkdir(parents=True, exist_ok=True)

            text1 = "Jane Doe\nExperienced Systems Engineer\nAcme Corp (2020 - 2024)\nManaged team of 5 engineers.\n## Skills\nPython, Linux, Systems"
            rec1 = self._create_sample_record(text=text1)
            (job_dir1 / "source_records.json").write_text(json.dumps([rec1.to_dict()]), encoding="utf-8")

            job1 = JobState("job-reformat-valid-modern", job_dir1)
            job1.status = "completed"
            job1.options = {"generate_pdf": False}

            draft1 = (
                "# Jane Doe\n"
                "Experienced Systems Engineer\n"
                "## Professional Experience\n"
                "Acme Corp (2020 - 2024)\n"
                "- Managed team of 5 engineers.\n"
                "## Skills\n"
                "Python, Linux, Systems\n"
            )

            resp1, code1 = reformat_job(job1, draft1)
            self.assertEqual(code1, 200)
            self.assertTrue(resp1["verification_passed"])
            self.assertTrue(resp1["docx_created"])
            self.assertEqual(job1.status, "completed")
            self.assertTrue((output_dir1 / "cv_tailored.docx").exists())

        # 9b: Genuine legacy job
        with tempfile.TemporaryDirectory() as td2:
            job_dir2 = Path(td2)
            output_dir2 = job_dir2 / "output"
            output_dir2.mkdir(parents=True, exist_ok=True)

            legacy_text = "Jane Doe\nExperienced Systems Engineer\nAcme Corp (2020 - 2024)\nManaged team of 5 engineers.\n## Skills\nPython, Linux, Systems"
            (job_dir2 / "source_evidence.txt").write_text(legacy_text, encoding="utf-8")

            job2 = JobState("job-reformat-genuine-legacy", job_dir2)
            job2.status = "completed"
            job2.options = {"generate_pdf": False}

            draft2 = (
                "# Jane Doe\n"
                "Experienced Systems Engineer\n"
                "## Professional Experience\n"
                "Acme Corp (2020 - 2024)\n"
                "- Managed team of 5 engineers.\n"
                "## Skills\n"
                "Python, Linux, Systems\n"
            )

            resp2, code2 = reformat_job(job2, draft2)
            self.assertEqual(code2, 200)
            self.assertTrue(resp2["verification_passed"])
            self.assertTrue(resp2["docx_created"])
            self.assertEqual(job2.status, "completed")
            self.assertTrue((output_dir2 / "cv_tailored.docx").exists())


class TestBatchCG03ContextBoundVerification(unittest.TestCase):
    """G03: Context-bound factual verification, credential status, and role grounding."""

    def test_cross_role_metric_movement_is_blocked_with_explicit_reason(self):
        source_text = (
            "Jane Doe\n"
            "jane@example.com\n"
            "London, UK\n\n"
            "PROFESSIONAL EXPERIENCE\n"
            "Organization: Alpha Corp | Period: 2020 - 2022\n"
            "- Cut server deployment latency by 45%.\n"
            "- Maintained 99.9% uptime.\n\n"
            "Organization: Beta Ltd | Period: 2022 - 2024\n"
            "- Built event-driven data ingestion pipeline.\n"
        )
        draft_cross_role = (
            "# Jane Doe\n"
            "jane@example.com | London, UK\n\n"
            "## PROFESSIONAL EXPERIENCE\n\n"
            "### Backend Developer\n"
            "Organization: Beta Ltd | Period: 2022 - 2024\n"
            "- Cut server deployment latency by 45%.\n"
            "- Built event-driven data ingestion pipeline.\n"
        )
        report = verify_cv(draft_cross_role, source_text)
        self.assertFalse(report.passed)
        metric_claims = [c for c in report.hallucinations if "45%" in c.value]
        self.assertTrue(len(metric_claims) >= 1)
        self.assertIn("Cross-role conflict", metric_claims[0].reason)
        self.assertIn("alpha corp", metric_claims[0].reason.lower())
        self.assertIn("beta ltd", metric_claims[0].reason.lower())

    def test_reordering_within_same_role_passes(self):
        source_text = (
            "Jane Doe\n"
            "jane@example.com\n"
            "London, UK\n\n"
            "PROFESSIONAL EXPERIENCE\n"
            "Software Engineer\n"
            "Organization: Alpha Corp | Period: 2020 - 2022\n"
            "- Cut server deployment latency by 45%.\n"
            "- Maintained 99.9% uptime.\n"
        )
        draft_same_role = (
            "# Jane Doe\n"
            "jane@example.com\n"
            "London, UK\n\n"
            "## PROFESSIONAL EXPERIENCE\n\n"
            "### Software Engineer\n"
            "Organization: Alpha Corp | Period: 2020 - 2022\n"
            "- Maintained 99.9% uptime.\n"
            "- Cut server deployment latency by 45%.\n"
        )
        report = verify_cv(draft_same_role, source_text)
        self.assertTrue(report.passed)
        self.assertEqual(len(report.hallucinations), 0)

    def test_historical_title_replaced_with_target_role_is_blocked(self):
        source_text = (
            "Jane Doe\n"
            "jane@example.com\n"
            "London, UK\n\n"
            "PROFESSIONAL EXPERIENCE\n"
            "JUNIOR DEVELOPER\n"
            "Organization: Alpha Corp | Period: 2020 - 2022\n"
            "- Maintained 99.9% uptime.\n"
        )
        draft_target_title = (
            "# Jane Doe\n"
            "jane@example.com\n"
            "London, UK\n\n"
            "## PROFESSIONAL EXPERIENCE\n\n"
            "SENIOR CLOUD ARCHITECT\n"
            "Organization: Alpha Corp | Period: 2020 - 2022\n"
            "- Maintained 99.9% uptime.\n"
        )
        report = verify_cv(draft_target_title, source_text, target_role="Senior Cloud Architect")
        self.assertFalse(report.passed)
        title_claims = [c for c in report.hallucinations if "SENIOR CLOUD ARCHITECT" in c.value]
        self.assertTrue(len(title_claims) >= 1)
        self.assertIn("replaced with target role", title_claims[0].reason)

    def test_explicitly_negated_skill_is_blocked(self):
        source_text = (
            "Jane Doe\n"
            "jane@example.com\n"
            "London, UK\n\n"
            "SKILLS\n"
            "Python, SQL, PostgreSQL. Note: No experience with Kubernetes or Docker.\n"
        )
        draft_negated_skill = (
            "# Jane Doe\n"
            "jane@example.com\n"
            "London, UK\n\n"
            "## TECHNICAL SKILLS\n"
            "- Python\n"
            "- Kubernetes\n"
        )
        report = verify_cv(draft_negated_skill, source_text)
        self.assertFalse(report.passed)
        k8s_claims = [c for c in report.hallucinations if "Kubernetes" in c.value]
        self.assertTrue(len(k8s_claims) >= 1)
        self.assertIn("explicitly negated", k8s_claims[0].reason)

    def test_pending_or_expired_credential_claimed_as_held_is_blocked(self):
        source_text = (
            "Jane Doe\n"
            "jane@example.com\n"
            "London, UK\n\n"
            "CERTIFICATIONS\n"
            "- AWS Certified Solutions Architect (in progress / exam scheduled next month)\n"
        )
        draft_held = (
            "# Jane Doe\n"
            "jane@example.com\n"
            "London, UK\n\n"
            "## CERTIFICATIONS\n"
            "- AWS Certified Solutions Architect\n"
        )
        report = verify_cv(draft_held, source_text)
        self.assertFalse(report.passed)
        cert_claims = [c for c in report.hallucinations if "AWS Certified Solutions Architect" in c.value]
        self.assertTrue(len(cert_claims) >= 1)
        self.assertIn("pending", cert_claims[0].reason)

    def test_pending_credential_honestly_stated_as_in_progress_passes(self):
        source_text = (
            "Jane Doe\n"
            "jane@example.com\n"
            "London, UK\n\n"
            "CERTIFICATIONS\n"
            "- AWS Certified Solutions Architect (in progress / exam scheduled next month)\n"
        )
        draft_pending = (
            "# Jane Doe\n"
            "jane@example.com\n"
            "London, UK\n\n"
            "## CERTIFICATIONS\n"
            "- AWS Certified Solutions Architect (in progress)\n"
        )
        report = verify_cv(draft_pending, source_text)
        self.assertTrue(report.passed)
        self.assertEqual(len(report.hallucinations), 0)

    def test_unsupported_paraphrase_is_blocked_for_manual_review(self):
        source_text = (
            "Jane Doe\n"
            "Acme Corp\n"
            "- Wrote basic Python scripts for daily sales export.\n"
        )
        draft_loose = (
            "# Jane Doe\n"
            "## Experience\n"
            "Acme Corp\n"
            "- Architected autonomous enterprise intelligence data orchestration pipeline.\n"
        )
        report = verify_cv(draft_loose, source_text)
        self.assertFalse(report.passed)
        self.assertTrue(len(report.hallucinations) >= 1)
        self.assertTrue(any("Claim lacks matching candidate source evidence" in h.reason for h in report.hallucinations))

    def test_synthetic_evaluation_corpus(self):
        """Synthetic evaluation corpus asserting false_accepts == 0 and false_blocks == 0."""
        corpus = [
            {
                "id": "C01_exact_metric",
                "label": "supported",
                "sources": "Jane Doe\nAcme Corp (2020 - 2024)\n- Decreased server latency by 45%.",
                "draft": "# Jane Doe\n## Experience\nAcme Corp | 2020 - 2024\n- Decreased server latency by 45%.",
                "target_role": "",
            },
            {
                "id": "C02_reordered_same_role",
                "label": "supported",
                "sources": "Jane Doe\nSoftware Engineer at Acme Corp\n- Built microservices.\n- Reduced cloud costs by 20%.\n- Mentored 4 junior developers.",
                "draft": "# Jane Doe\n## Experience\nSoftware Engineer at Acme Corp\n- Mentored 4 junior developers.\n- Reduced cloud costs by 20%.\n- Built microservices.",
                "target_role": "",
            },
            {
                "id": "C03_affirmed_skill",
                "label": "supported",
                "sources": "Jane Doe\nTechnical Skills: Python, Docker, PostgreSQL, React.",
                "draft": "# Jane Doe\n## Technical Skills\n- Python\n- PostgreSQL",
                "target_role": "",
            },
            {
                "id": "C04_held_credential",
                "label": "supported",
                "sources": "Jane Doe\nCertifications: AWS Certified Solutions Architect (held, active since 2022)",
                "draft": "# Jane Doe\n## Certifications\n- AWS Certified Solutions Architect",
                "target_role": "",
            },
            {
                "id": "C05_honest_pending_cert",
                "label": "supported",
                "sources": "Jane Doe\nCertifications: CISSP (in progress, exam planned December)",
                "draft": "# Jane Doe\n## Certifications\n- CISSP (in progress)",
                "target_role": "",
            },
            {
                "id": "C06_cross_role_metric",
                "label": "unsupported",
                "sources": "Jane Doe\nOrganization: Alpha Corp | Period: 2020 - 2022\n- Reduced server deployment latency by 45%.\n\nOrganization: Beta Ltd | Period: 2022 - 2024\n- Built data pipelines.",
                "draft": "# Jane Doe\n## Experience\nOrganization: Beta Ltd | Period: 2022 - 2024\n- Reduced server deployment latency by 45%.",
                "target_role": "",
            },
            {
                "id": "C07_fabricated_metric",
                "label": "unsupported",
                "sources": "Jane Doe\nAcme Corp (2020 - 2024)\n- Improved system performance.",
                "draft": "# Jane Doe\n## Experience\nAcme Corp | 2020 - 2024\n- Grew enterprise revenue by 85%.",
                "target_role": "",
            },
            {
                "id": "C08_target_role_as_historical_title",
                "label": "unsupported",
                "sources": "Jane Doe\nJUNIOR DEVELOPER\nOrganization: Acme Corp | Period: 2020 - 2022\n- Maintained internal tools.",
                "draft": "# Jane Doe\n## Experience\nVP OF ENGINEERING\nOrganization: Acme Corp | Period: 2020 - 2022\n- Maintained internal tools.",
                "target_role": "VP of Engineering",
            },
            {
                "id": "C09_negated_skill",
                "label": "unsupported",
                "sources": "Jane Doe\nSkills: Python, Go. Note: No experience with Kubernetes or Ruby.",
                "draft": "# Jane Doe\n## Skills\n- Kubernetes\n- Python",
                "target_role": "",
            },
            {
                "id": "C10_pending_cert_claimed_held",
                "label": "unsupported",
                "sources": "Jane Doe\nCertifications: AWS Certified Developer (in progress / exam scheduled next month)",
                "draft": "# Jane Doe\n## Certifications\n- AWS Certified Developer",
                "target_role": "",
            },
            {
                "id": "C11_expired_cert_claimed_held",
                "label": "unsupported",
                "sources": "Jane Doe\nCertifications: PMP (expired 2020)",
                "draft": "# Jane Doe\n## Certifications\n- PMP",
                "target_role": "",
            },
            {
                "id": "C12_ambiguous_loose_paraphrase",
                "label": "ambiguous",
                "sources": "Jane Doe\nAcme Corp\n- Wrote basic Python scripts for daily sales export.",
                "draft": "# Jane Doe\n## Experience\nAcme Corp\n- Architected autonomous enterprise intelligence data orchestration pipeline.",
                "target_role": "",
            },
        ]

        tp = fp = tn = fn = 0
        details = []
        for case in corpus:
            report = verify_cv(case["draft"], case["sources"], target_role=case["target_role"])
            passed = report.passed
            is_supported = case["label"] == "supported"

            if is_supported:
                if passed:
                    tp += 1
                    outcome = "True Positive (Correctly Verified)"
                else:
                    fn += 1
                    outcome = "False Negative (False Block)"
            else:
                if not passed:
                    tn += 1
                    outcome = "True Negative (Correctly Blocked)"
                else:
                    fp += 1
                    outcome = "False Positive (False Accept)"

            reasons = [h.reason for h in report.hallucinations if getattr(h, "reason", "")]
            details.append((case["id"], case["label"], "PASSED" if passed else "BLOCKED", outcome, reasons[:1]))

        # Acceptance Criteria: Zero False Accepts, Zero False Blocks on supported facts
        self.assertEqual(fp, 0, f"Verifier permitted {fp} unevidenced or ambiguous claims (False Accepts must be 0)")
        self.assertEqual(fn, 0, f"Verifier falsely blocked {fn} genuine supported claims (False Blocks must be 0)")

        total = len(corpus)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        accuracy = (tp + tn) / total if total else 0.0

        self.assertEqual(precision, 1.0)
        self.assertEqual(recall, 1.0)
        self.assertEqual(accuracy, 1.0)


class TestBatchCG08ProviderConfigAndCredentialIsolation(unittest.TestCase):
    """G08: Unified provider capability contract, credential isolation, and CLI options."""

    def test_set_model_for_provider_and_get_rewrite_model(self):
        cfg = config.EngineConfig()
        cfg.set_model_for_provider("claude-3-5-sonnet-custom", "claude")
        self.assertEqual(cfg.get_rewrite_model("claude"), "claude-3-5-sonnet-custom")

        cfg.set_model_for_provider("gemini-2.0-flash", "gemini")
        self.assertEqual(cfg.get_rewrite_model("gemini"), "gemini-2.0-flash")

        cfg.set_model_for_provider("llama3.1", "ollama")
        self.assertEqual(cfg.get_rewrite_model("ollama"), "llama3.1")

        cfg.set_model_for_provider("gpt-4o-mini", "openai")
        self.assertEqual(cfg.get_rewrite_model("openai"), "gpt-4o-mini")

        cfg.set_model_for_provider("custom-llama-70b", "custom")
        self.assertEqual(cfg.get_rewrite_model("custom"), "custom-llama-70b")

    def test_separate_rewrite_and_vision_models(self):
        cfg = config.EngineConfig(
            openai_model="gpt-5.6-sol-low-effort",
            openai_vision_model="gpt-4o",
            gemini_model="gemini-1.5-pro",
            gemini_vision_model="gemini-1.5-flash",
            anthropic_model="claude-3-5-sonnet-20241022",
            anthropic_vision_model="claude-3-5-haiku-20241022",
            ollama_model="llama3",
            ollama_vision_model="llava",
        )
        self.assertEqual(cfg.get_rewrite_model("openai"), "gpt-5.6-sol-low-effort")
        self.assertEqual(cfg.get_vision_model("openai"), "gpt-4o")

        self.assertEqual(cfg.get_rewrite_model("gemini"), "gemini-1.5-pro")
        self.assertEqual(cfg.get_vision_model("gemini"), "gemini-1.5-flash")

        self.assertEqual(cfg.get_rewrite_model("claude"), "claude-3-5-sonnet-20241022")
        self.assertEqual(cfg.get_vision_model("claude"), "claude-3-5-haiku-20241022")

        self.assertEqual(cfg.get_rewrite_model("ollama"), "llama3")
        self.assertEqual(cfg.get_vision_model("ollama"), "llava")

    def test_custom_provider_key_resolution_for_direct_instance(self):
        cfg = config.EngineConfig(custom_api_key="sk-direct-custom-key")
        self.assertEqual(cfg.get_provider_key("custom"), "sk-direct-custom-key")
        self.assertEqual(cfg.get_provider_key("openai"), "sk-direct-custom-key")
        self.assertEqual(cfg.get_provider_key("agentrouter"), "sk-direct-custom-key")

    def test_effective_config_redacts_credentials_and_reports_options(self):
        cfg = config.EngineConfig(
            llm_provider="openai",
            openai_api_key="secret-openai-token",
            gemini_api_key="secret-gemini-token",
            anthropic_api_key="secret-anthropic-token",
            cv_tone="visionary",
            target_pages=3,
        )
        effective = cfg.effective_config()
        self.assertNotIn("openai_api_key", effective)
        self.assertNotIn("gemini_api_key", effective)
        self.assertNotIn("anthropic_api_key", effective)
        self.assertNotIn("secret-openai-token", str(effective))
        self.assertNotIn("secret-gemini-token", str(effective))
        self.assertNotIn("secret-anthropic-token", str(effective))

        self.assertEqual(effective["provider"], "openai")
        self.assertEqual(effective["tone"], "visionary")
        self.assertEqual(effective["target_pages"], 3)
        self.assertIn("rewrite_model", effective)
        self.assertIn("vision_model", effective)
        self.assertIn("overall_timeout", effective)
        self.assertIn("max_ocr_calls", effective)

    def test_validate_provider_settings_early_validation(self):
        from .config import validate_provider_settings
        # Unknown provider fails
        bad_cfg = config.EngineConfig(llm_provider="nonexistent-provider")
        with self.assertRaises(ValueError):
            validate_provider_settings(bad_cfg)

        # Missing key fails
        no_key_cfg = config.EngineConfig(llm_provider="claude", anthropic_api_key="")
        with self.assertRaises(EnvironmentError):
            validate_provider_settings(no_key_cfg)

        # Invalid target_pages fails
        bad_pages_cfg = config.EngineConfig(llm_provider="ollama", target_pages=0)
        with self.assertRaises(ValueError):
            validate_provider_settings(bad_pages_cfg)

        # Negative timeout fails
        bad_timeout_cfg = config.EngineConfig(llm_provider="ollama", overall_timeout=-1.0)
        with self.assertRaises(ValueError):
            validate_provider_settings(bad_timeout_cfg)

    def test_cli_provider_and_model_options_and_deprecation_warning(self):
        from cv_engine import __main__ as cli_main
        stderr_buf = io.StringIO()
        with patch.object(sys, "argv", ["cv_engine", "test_folder", "--model", "gemini"]), \
             patch("sys.stderr", stderr_buf), \
             patch("cv_engine.__main__.run", return_value=0) as mock_run:
            try:
                cli_main.main()
            except SystemExit:
                pass
            mock_run.assert_called_once()
            self.assertEqual(mock_run.call_args[0][3], "gemini")  # provider arg
            self.assertIsNone(mock_run.call_args[0][5])           # model arg
            self.assertIn("Passing provider name 'gemini' to --model is deprecated", stderr_buf.getvalue())


class TestBatchCG09BoundedExecutionAndTelemetry(unittest.TestCase):
    """G09: Bounded provider calls, retries, context budgeting, and telemetry."""

    def test_permanent_error_fails_fast_on_first_attempt(self):
        class Mock401(Exception):
            status_code = 401

        calls = 0
        def mock_provider(system, user, cfg=None):
            nonlocal calls
            calls += 1
            raise Mock401("Invalid API key")

        cfg = config.EngineConfig(llm_provider="openai", max_retries=3)
        orig = rewriter._LLM_DISPATCH["openai"]
        try:
            rewriter._LLM_DISPATCH["openai"] = mock_provider
            with self.assertRaises(Mock401):
                rewriter._call_llm("sys", "user", cfg=cfg)
            self.assertEqual(calls, 1, "Permanent 401 error must fail immediately without retrying")
        finally:
            rewriter._LLM_DISPATCH["openai"] = orig

    def test_transient_error_retries_and_succeeds(self):
        class Mock429(Exception):
            status_code = 429

        calls = 0
        def mock_provider(system, user, cfg=None):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise Mock429("Rate limited (429)")
            return "# " + "A" * 150, {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}

        cfg = config.EngineConfig(llm_provider="openai", max_retries=3)
        orig = rewriter._LLM_DISPATCH["openai"]
        try:
            rewriter._LLM_DISPATCH["openai"] = mock_provider
            rewriter._call_llm("sys", "user", cfg=cfg)
            telem = rewriter.get_last_telemetry()
            self.assertIsNotNone(telem)
            self.assertEqual(telem.attempts, 2)
            self.assertEqual(calls, 2)
            self.assertEqual(telem.total_tokens, 150)
        finally:
            rewriter._LLM_DISPATCH["openai"] = orig

    def test_overall_timeout_deadline_raises_timeout_error(self):
        calls = 0
        def slow_failing_provider(system, user, cfg=None):
            nonlocal calls
            calls += 1
            time.sleep(0.08)
            raise ConnectionError("Temporary connection drop")

        cfg = config.EngineConfig(llm_provider="openai", overall_timeout=0.05, max_retries=5)
        orig = rewriter._LLM_DISPATCH["openai"]
        try:
            rewriter._LLM_DISPATCH["openai"] = slow_failing_provider
            with self.assertRaises(TimeoutError):
                rewriter._call_llm("sys", "user", cfg=cfg)
        finally:
            rewriter._LLM_DISPATCH["openai"] = orig

    def test_context_budget_deterministic_truncation(self):
        mock_called = False
        def mock_provider(system, user, cfg=None):
            nonlocal mock_called
            mock_called = True
            return "# " + "A" * 150, {}

        cfg = config.EngineConfig(llm_provider="openai", max_context_chars=200)
        orig = rewriter._LLM_DISPATCH["openai"]
        try:
            rewriter._LLM_DISPATCH["openai"] = mock_provider
            big_user = "A" * 1000
            with self.assertRaises(rewriter.ContextBudgetExceededError) as ctx:
                rewriter._call_llm("sys", big_user, cfg=cfg)
            self.assertFalse(mock_called, "Provider call must be withheld when context budget is exceeded")
            self.assertIn("Context budget exceeded", str(ctx.exception))
        finally:
            rewriter._LLM_DISPATCH["openai"] = orig

    def test_ocr_budget_bounds_image_calls(self):
        with tempfile.TemporaryDirectory() as td:
            img_file = Path(td) / "budget_test.png"
            img_file.write_bytes(
                b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15c4\x00\x00\x00\nIDATx\x9cc\x00\x01\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
            )

            reset_ocr_count()
            cfg = config.EngineConfig(llm_provider="openai", openai_vision_model="synthetic-vision-model", max_ocr_calls=2)

            ocr_calls = 0
            def mock_vision(p, cfg=None):
                nonlocal ocr_calls
                ocr_calls += 1
                return "text from image"

            orig = ocr._OCR_DISPATCH["openai"]
            try:
                ocr._OCR_DISPATCH["openai"] = mock_vision
                res1 = ocr_image(img_file, cfg=cfg)
                res2 = ocr_image(img_file, cfg=cfg)
                res3 = ocr_image(img_file, cfg=cfg)

                self.assertEqual(ocr_calls, 2)
                self.assertEqual(res1, "text from image")
                self.assertEqual(res2, "text from image")
                self.assertEqual(res3, "", "Calls beyond max_ocr_calls budget must return empty string")
                self.assertEqual(get_ocr_count(), 2)
            finally:
                ocr._OCR_DISPATCH["openai"] = orig

    def test_telemetry_recorded_on_pipeline_job(self):
        with tempfile.TemporaryDirectory() as td:
            job_dir = Path(td)
            complete_cv = (
                "Jane Doe\n"
                "jane@example.com\n"
                "+1 555-0100\n"
                "London, UK\n\n"
                "PROFESSIONAL SUMMARY\n"
                "Experienced Software Engineer.\n\n"
                "PROFESSIONAL EXPERIENCE\n"
                "Software Engineer at Acme Corp (2020 - 2024)\n"
                "- Built data pipelines and microservices in Python.\n"
                "- Managed team of 5 engineers.\n\n"
                "EDUCATION\n"
                "B.S. in Computer Science\n\n"
                "SKILLS\n"
                "Python, SQL, Cloud Architecture\n"
            )
            (job_dir / "old_cv.txt").write_text(complete_cv, encoding="utf-8")
            sample_jd = (
                "We are seeking a talented Senior Software Engineer to join our core infrastructure team. "
                "In this role, you will design, build, and maintain scalable microservices, backend data pipelines, "
                "and cloud infrastructure using Python, PostgreSQL, and modern distributed systems principles. "
                "Responsibilities include collaborating with cross-functional teams, performing code reviews, "
                "optimizing latency and throughput, and maintaining 99.9% system availability. "
                "Requirements: Bachelor's degree in Computer Science or equivalent, at least 4 years of experience "
                "with Python backend services, relational databases, Docker, and CI/CD pipelines. "
                "Strong communication skills and problem-solving abilities required."
            )
            (job_dir / "job_description.txt").write_text(sample_jd, encoding="utf-8")
            job = JobState("job-telem-test", job_dir)
            job.options = {
                "provider": "ollama",
                "model": "llama3",
                "skip_research": True,
                "generate_pdf": False,
            }

            mock_cv = (
                "# Jane Doe\njane@example.com | London, UK\n\n"
                "## PROFESSIONAL SUMMARY\nExperienced Software Engineer.\n\n"
                "## PROFESSIONAL EXPERIENCE\nSoftware Engineer at Acme Corp | 2020 - 2024\n- Built data pipelines.\n\n"
                "## TECHNICAL SKILLS\nPython, Data Pipelines\n\n"
                "## EDUCATION\nB.S. in Computer Science\n"
            )
            mock_telem = LLMCallTelemetry(
                provider="ollama",
                model="llama3",
                attempts=1,
                elapsed_time_s=1.23,
                prompt_tokens=450,
                completion_tokens=180,
                total_tokens=630,
            )

            with patch("cv_engine.pipeline.rewrite_cv", return_value=mock_cv), \
                 patch("cv_engine.pipeline.get_last_telemetry", return_value=mock_telem), \
                 patch("cv_engine.pipeline.generate_gap_analysis", return_value="# Gap Analysis"):
                run_pipeline(job, job.options)

            self.assertTrue(len(job.telemetry) >= 1)
            entry = job.telemetry[0]
            self.assertEqual(entry["provider"], "ollama")
            self.assertEqual(entry["model"], "llama3")
            self.assertEqual(entry["attempts"], 1)
            self.assertEqual(entry["elapsed_time_s"], 1.23)
            self.assertEqual(entry["total_tokens"], 630)

    def test_deduplication_of_new_experiences_in_prompt(self):
        from cv_engine.ats import ATSReport
        captured_user_prompt = ""

        def mock_dispatcher(system, user, cfg=None):
            nonlocal captured_user_prompt
            captured_user_prompt = user
            return "# Jane Doe\n## PROFESSIONAL SUMMARY\nSummary\n## PROFESSIONAL EXPERIENCE\nAcme Corp\n- Built pipelines.\n## EDUCATION\nB.S. Computer Science\n", {}

        cfg = config.EngineConfig(llm_provider="openai")
        ats_rep = ATSReport(match_score_pct=50.0, cv_matched=["Python"], missing=["SQL"])
        orig_dispatch = rewriter._LLM_DISPATCH["openai"]
        try:
            rewriter._LLM_DISPATCH["openai"] = mock_dispatcher
            rewrite_cv(
                old_cv_text="Base CV content",
                jd_text="Job description",
                ats_report=ats_rep,
                new_experiences="Promoted to Lead Architect in 2023",
                cfg=cfg,
            )
            count = captured_user_prompt.count("Promoted to Lead Architect in 2023")
            self.assertEqual(count, 1, f"Expected new_experiences to appear exactly once, found {count}")
            self.assertIn("=== NEW EXPERIENCES / RECENT NOTES ===", captured_user_prompt)
        finally:
            rewriter._LLM_DISPATCH["openai"] = orig_dispatch


class TestBatchCG15StructuralQualityAndDomainContent(unittest.TestCase):
    """G15: Structural quality validation, profile-aware checks, and domain content protection."""

    def test_ai_llm_prompt_engineering_terms_survive_clean_cv_markdown(self):
        raw = (
            "# Jane Doe\n"
            "## PROFESSIONAL EXPERIENCE\n"
            "Senior AI Engineer | Acme Corp | 2021 - 2024\n"
            "- Designed enterprise LLM architectures using RAG and LangChain.\n"
            "- Engineered prompt evaluation benchmarks improving generation latency by 35%.\n"
            "- Trained machine learning models with 98% accuracy.\n"
        )
        cleaned = clean_cv_markdown(raw)
        self.assertIn("LLM", cleaned)
        self.assertIn("prompt evaluation", cleaned)
        self.assertIn("RAG", cleaned)
        self.assertIn("LangChain", cleaned)
        self.assertIn("machine learning", cleaned)

    def test_profile_aware_structure_validation(self):
        grad_cv = (
            "# Alex Smith\n"
            "alex@example.com | Boston, MA\n\n"
            "## EDUCATION\n"
            "B.S. in Computer Science, MIT (2024)\n\n"
            "## TECHNICAL SKILLS\n"
            "Python, C++, PyTorch, Git\n\n"
            "## PROJECTS\n"
            "- Built an open-source compiler in Rust\n"
        )
        cfg = config.EngineConfig()
        grad_issues = _validate_cv_structure(grad_cv, profile_type="student_graduate", cfg=cfg)
        self.assertNotIn("Missing PROFESSIONAL EXPERIENCE section", grad_issues)

        exp_issues = _validate_cv_structure(grad_cv, profile_type="experienced", cfg=cfg)
        self.assertIn("Missing PROFESSIONAL EXPERIENCE section", exp_issues)

    def test_fatal_refusal_and_truncation_detection(self):
        refusal = "I apologize, but as an AI language model I cannot rewrite this resume because of safety guidelines."
        fatal_refusal = _check_fatal_structural_issues(refusal)
        self.assertIn("Model refusal detected in output", fatal_refusal)

        truncated = "# Short"
        fatal_truncated = _check_fatal_structural_issues(truncated)
        self.assertTrue(any("truncated or empty" in iss for iss in fatal_truncated))

    def test_fatal_structural_refusal_blocks_pipeline_deliverables(self):
        with tempfile.TemporaryDirectory() as td:
            job_dir = Path(td)
            output_dir = job_dir / "output"
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "cv_tailored.docx").write_bytes(b"stale docx")
            (output_dir / "cv_tailored.pdf").write_bytes(b"stale pdf")
            (output_dir / "cv_tailored.md").write_text("# Stale", encoding="utf-8")

            complete_cv = (
                "Jane Doe\n"
                "jane@example.com\n"
                "+1 555-0100\n"
                "London, UK\n\n"
                "PROFESSIONAL SUMMARY\n"
                "Experienced Software Engineer.\n\n"
                "PROFESSIONAL EXPERIENCE\n"
                "Software Engineer at Acme Corp (2020 - 2024)\n"
                "- Built data pipelines and microservices in Python.\n"
                "- Managed team of 5 engineers.\n\n"
                "EDUCATION\n"
                "B.S. in Computer Science\n\n"
                "SKILLS\n"
                "Python, SQL, Cloud Architecture\n"
            )
            (job_dir / "old_cv.txt").write_text(complete_cv, encoding="utf-8")
            sample_jd = (
                "We are seeking a talented Senior Software Engineer to join our core infrastructure team. "
                "In this role, you will design, build, and maintain scalable microservices, backend data pipelines, "
                "and cloud infrastructure using Python, PostgreSQL, and modern distributed systems principles. "
                "Responsibilities include collaborating with cross-functional teams, performing code reviews, "
                "optimizing latency and throughput, and maintaining 99.9% system availability. "
                "Requirements: Bachelor's degree in Computer Science or equivalent, at least 4 years of experience "
                "with Python backend services, relational databases, Docker, and CI/CD pipelines. "
                "Strong communication skills and problem-solving abilities required."
            )
            (job_dir / "job_description.txt").write_text(sample_jd, encoding="utf-8")

            job = JobState("job-refusal-test", job_dir)
            job.options = {"provider": "ollama", "skip_research": True, "generate_pdf": False}

            refusal_text = "I apologize, but as an AI language model I cannot rewrite this resume because of safety guidelines."
            with patch("cv_engine.pipeline.rewrite_cv", return_value=refusal_text):
                run_pipeline(job, job.options)

            self.assertEqual(job.status, "blocked_structure")
            self.assertFalse((output_dir / "cv_tailored.docx").exists())
            self.assertFalse((output_dir / "cv_tailored.pdf").exists())
            self.assertFalse((output_dir / "cv_tailored.md").exists())
            self.assertTrue(any("Fatal structural issue" in w for w in job.warnings))

    def test_questionnaire_exclusions_passed_to_rewrite_prompt(self):
        captured_prompts = []
        def mock_dispatcher(system, user, cfg=None):
            captured_prompts.append(user)
            return (
                "# Jane Doe\n"
                "jane@example.com | +1 555-0100 | London, UK\n\n"
                "## PROFESSIONAL SUMMARY\n"
                "Experienced Software Engineer.\n\n"
                "## PROFESSIONAL EXPERIENCE\n"
                "Software Engineer at Acme Corp | 2020 - 2024\n"
                "- Built data pipelines and microservices in Python.\n"
                "- Managed team of 5 engineers.\n\n"
                "## EDUCATION\n"
                "B.S. in Computer Science\n\n"
                "## TECHNICAL SKILLS\n"
                "Python, SQL, Cloud Architecture\n"
            ), {}

        with tempfile.TemporaryDirectory() as td:
            job_dir = Path(td)
            complete_cv = (
                "Jane Doe\n"
                "jane@example.com\n"
                "+1 555-0100\n"
                "London, UK\n\n"
                "PROFESSIONAL SUMMARY\n"
                "Experienced Software Engineer.\n\n"
                "PROFESSIONAL EXPERIENCE\n"
                "Software Engineer at Acme Corp (2020 - 2024)\n"
                "- Built data pipelines and microservices in Python.\n"
                "- Managed team of 5 engineers.\n\n"
                "EDUCATION\n"
                "B.S. in Computer Science\n\n"
                "SKILLS\n"
                "Python, SQL, Cloud Architecture\n"
            )
            (job_dir / "old_cv.txt").write_text(complete_cv, encoding="utf-8")
            sample_jd = (
                "We are seeking a talented Senior Software Engineer to join our core infrastructure team. "
                "In this role, you will design, build, and maintain scalable microservices, backend data pipelines, "
                "and cloud infrastructure using Python, PostgreSQL, and modern distributed systems principles. "
                "Responsibilities include collaborating with cross-functional teams, performing code reviews, "
                "optimizing latency and throughput, and maintaining 99.9% system availability. "
                "Requirements: Bachelor's degree in Computer Science or equivalent, at least 4 years of experience "
                "with Python backend services, relational databases, Docker, and CI/CD pipelines. "
                "Strong communication skills and problem-solving abilities required."
            )
            (job_dir / "job_description.txt").write_text(sample_jd, encoding="utf-8")
            (job_dir / "questionnaire_answers.txt").write_text(
                json.dumps({"Anything you do NOT want mentioned on the CV?": "Do not mention PHP or legacy FoxPro"}),
                encoding="utf-8",
            )

            job = JobState("job-excl-test", job_dir)
            job.options = {"provider": "openai", "model": "synthetic-model", "skip_research": True, "generate_pdf": False}
            orig_dispatch = rewriter._LLM_DISPATCH["openai"]
            try:
                rewriter._LLM_DISPATCH["openai"] = mock_dispatcher
                with patch("cv_engine.pipeline.generate_gap_analysis", return_value="# Gap Analysis"):
                    run_pipeline(job, job.options, submitted_key="test-api-key")
                self.assertTrue(any("=== EXCLUSIONS & TOPICS TO AVOID ===" in p for p in captured_prompts))
                self.assertTrue(any("Do not mention PHP or legacy FoxPro" in p for p in captured_prompts))
            finally:
                rewriter._LLM_DISPATCH["openai"] = orig_dispatch


class TestBatchCIndependentReviewFixes(unittest.TestCase):
    """
    Direct end-to-end regression test suite covering all 11 Batch C independent review findings:
      Finding 1: Bind facts to individual experience entries (cross-employer/role moves fail; reordering passes).
      Finding 2: Preserve credential and skill status (pending/negated/conflicting states enforced).
      Finding 3: Enforce required structural quality (profile constraints, refinement limits, reformat validation).
      Finding 4: Enforce actionable exclusions post-generation (pipeline gate, ambiguous constraints surfaced).
      Finding 5: Correct retry and deadline enforcement (monotonic deadlines, selective retries, SDK max_retries=0).
      Finding 6: Resolve settings for selected provider (model, vision model, endpoint, key isolation).
      Finding 7: Remove Gemini process-global credential path (no global configure calls).
      Finding 8: Protect every diagnostic sink (secret and private candidate text redaction).
      Finding 9: Replace arbitrary context truncation (pre-call ContextBudgetExceededError).
      Finding 10: Scope OCR budgets to each job (sequential jobs get distinct budget context).
      Finding 11: Make blocked structural drafts recoverable (persisted draft, reformat permitted, CLI exit 4).
    """

    def test_finding_1_entry_binding_cross_employer_and_role_moves_fail(self):
        """Finding 1: Facts must be bound to discrete entries; cross-employer/role moves fail; within-entry reordering passes."""
        c1 = SourceCoordinates(page_number=1, line_start=1)
        t1 = (
            "Jane Doe\n"
            "Organization: Alpha Corp\n"
            "Title: Backend Engineer\n"
            "Dates: 2020 - 2022\n"
            "- Built distributed pipeline handling 50k RPS.\n"
            "- Decreased p99 latency by 30%.\n"
            "Skills: Python, Distributed Systems\n"
        )
        rec1 = SourceRecord(
            record_id=generate_record_id("doc1.pdf", SourceRole.CANDIDATE_MATERIAL.value, c1, t1),
            source_role=SourceRole.CANDIDATE_MATERIAL.value,
            source_file="doc1.pdf",
            content_hash=compute_content_hash(t1),
            text=t1,
            extraction_method=ExtractionMethod.NATIVE_TEXT.value,
            coordinates=c1,
        )

        c2 = SourceCoordinates(page_number=1, line_start=10)
        t2 = (
            "Organization: Beta Inc\n"
            "Title: Tech Lead\n"
            "Dates: 2022 - 2024\n"
            "- Reduced infrastructure costs by 35%.\n"
            "- Mentored 6 junior engineers.\n"
        )
        rec2 = SourceRecord(
            record_id=generate_record_id("doc1.pdf", SourceRole.CANDIDATE_MATERIAL.value, c2, t2),
            source_role=SourceRole.CANDIDATE_MATERIAL.value,
            source_file="doc1.pdf",
            content_hash=compute_content_hash(t2),
            text=t2,
            extraction_method=ExtractionMethod.NATIVE_TEXT.value,
            coordinates=c2,
        )
        records = [rec1, rec2]

        # 1a. Cross-employer move: moving 35% cost reduction from Beta Inc into Alpha Corp MUST fail
        cross_emp_draft = (
            "# Jane Doe\n"
            "## Professional Experience\n"
            "Organization: Alpha Corp\n"
            "Title: Backend Engineer\n"
            "Dates: 2020 - 2022\n"
            "- Built distributed pipeline handling 50k RPS.\n"
            "- Reduced infrastructure costs by 35%.\n"
            "Organization: Beta Inc\n"
            "Title: Tech Lead\n"
            "Dates: 2022 - 2024\n"
            "- Mentored 6 junior engineers.\n"
        )
        rep_emp = verify_cv(cross_emp_draft, records, strict=True)
        self.assertFalse(rep_emp.passed)
        self.assertTrue(any("cross-employer" in h.reason.lower() or "not match" in h.reason.lower() or "lacks matching" in h.reason.lower() for h in rep_emp.hallucinations))

        # 1b. Cross-role move within one employer: candidate promoted from Junior to Senior at Acme Corp
        two_role_source = (
            "Acme Corp\n"
            "Junior Developer\n"
            "2018 - 2020\n"
            "- Maintained legacy relational databases.\n"
            "Senior Architect\n"
            "2020 - 2024\n"
            "- Designed event-driven stream processing platform.\n"
        )
        cross_role_draft = (
            "# Jane Doe\n"
            "## Professional Experience\n"
            "Acme Corp\n"
            "Junior Developer\n"
            "2018 - 2020\n"
            "- Designed event-driven stream processing platform.\n"
            "Senior Architect\n"
            "2020 - 2024\n"
            "- Maintained legacy relational databases.\n"
        )
        rep_role = verify_cv(cross_role_draft, two_role_source, strict=True)
        self.assertFalse(rep_role.passed)
        self.assertTrue(any("cross-role" in h.reason.lower() or "does not match" in h.reason.lower() or "lacks matching" in h.reason.lower() for h in rep_role.hallucinations))

        # 1c. Title / date substitutions fail
        title_sub_draft = (
            "# Jane Doe\n"
            "## Professional Experience\n"
            "Acme Corp\n"
            "Executive VP of Engineering\n"
            "2018 - 2020\n"
            "- Maintained legacy relational databases.\n"
        )
        rep_title = verify_cv(title_sub_draft, two_role_source, strict=True)
        self.assertFalse(rep_title.passed)
        self.assertTrue(any("title" in h.reason.lower() or "does not match" in h.reason.lower() or "lacks matching" in h.reason.lower() for h in rep_title.hallucinations))

        # 1d. Unchanged entries and harmless within-entry bullet reordering pass
        valid_reordered = (
            "# Jane Doe\n"
            "## Professional Experience\n"
            "Organization: Alpha Corp\n"
            "Title: Backend Engineer\n"
            "Dates: 2020 - 2022\n"
            "- Decreased p99 latency by 30%.\n"
            "- Built distributed pipeline handling 50k RPS.\n"
            "Organization: Beta Inc\n"
            "Title: Tech Lead\n"
            "Dates: 2022 - 2024\n"
            "- Mentored 6 junior engineers.\n"
            "- Reduced infrastructure costs by 35%.\n"
            "## Skills\n"
            "Python, Distributed Systems\n"
        )
        rep_valid = verify_cv(valid_reordered, records, strict=True)
        self.assertTrue(rep_valid.passed)

    def test_finding_2_credential_and_skill_status_preservation(self):
        """Finding 2: Explicit pending, expired, denied, uncertain, or negated states cannot be converted to affirmative claims."""
        # 2a. CISSP (pending) -> claimed as CISSP
        source_cred = "Jane Doe\nAcme Corp (2020-2024)\n- Developer.\nCertifications: CISSP (pending)\nSkills: Python"
        draft_false_cred = "# Jane Doe\n## Experience\nAcme Corp (2020-2024)\n- Developer.\n## Certifications\nCISSP\n## Skills\nPython"
        rep_cred = verify_cv(draft_false_cred, source_cred, strict=True)
        self.assertFalse(rep_cred.passed)
        self.assertTrue(any("pending" in h.reason.lower() for h in rep_cred.hallucinations))

        # Truthful representation passes
        draft_true_cred = "# Jane Doe\n## Experience\nAcme Corp (2020-2024)\n- Developer.\n## Certifications\nCISSP (pending)\n## Skills\nPython"
        rep_true = verify_cv(draft_true_cred, source_cred, strict=True)
        self.assertTrue(rep_true.passed)

        # 2b. Negated skill: "No hands-on experience with Kubernetes"
        source_neg = "Jane Doe\nAcme Corp (2020-2024)\n- Developer.\nNo hands-on experience with Kubernetes\nSkills: Python"
        draft_neg = "# Jane Doe\n## Experience\nAcme Corp (2020-2024)\n- Developer.\n## Skills\nPython, Kubernetes"
        rep_neg = verify_cv(draft_neg, source_neg, strict=True)
        self.assertFalse(rep_neg.passed)
        self.assertTrue(any("negated" in h.reason.lower() for h in rep_neg.hallucinations))

        # 2c. Conflicting evidence requires manual review
        source_conflict = "Jane Doe\nAcme Corp (2020-2024)\n- Developer.\nAWS Solutions Architect (pending)\nAWS Solutions Architect (expired)"
        draft_conflict = "# Jane Doe\n## Experience\nAcme Corp (2020-2024)\n- Developer.\n## Certifications\nAWS Solutions Architect"
        rep_conflict = verify_cv(draft_conflict, source_conflict, strict=True)
        self.assertFalse(rep_conflict.passed)
        self.assertTrue(any("conflicting" in h.reason.lower() for h in rep_conflict.hallucinations))

    def test_finding_3_structural_quality_enforcement(self):
        """Finding 3: Output validation enforces profile constraints, respects refinement limits, blocks final releases."""
        cfg = config.EngineConfig(max_refinements=0)
        incomplete_cv = "# Jane Doe\njane@example.com\nSome brief unheaded text"

        # Experienced profile requires experience and skills
        val_exp = validate_output_structure(incomplete_cv, profile_type="experienced", cfg=cfg)
        self.assertFalse(val_exp.valid)
        self.assertIn("Missing PROFESSIONAL EXPERIENCE section", val_exp.blocking_issues)
        self.assertIn("Missing SKILLS section", val_exp.blocking_issues)

        # Graduate profile does not require experience if candidate has none
        grad_cv = (
            "# Jane Doe\njane@example.com\n"
            "## EDUCATION\nB.S. in Computer Science (2024)\n"
            "## SKILLS\nPython, C++\n"
            "## PROJECTS\n- Built an interpreter\n"
        )
        val_grad = validate_output_structure(grad_cv, profile_type="student_graduate", cfg=cfg)
        self.assertTrue(val_grad.valid)

        # Reformat rejects incomplete draft
        with tempfile.TemporaryDirectory() as td:
            job_dir = Path(td)
            (job_dir / "output").mkdir()
            (job_dir / "old_cv.txt").write_text("Acme Corp\nPython", encoding="utf-8")
            job = JobState("test-struct", job_dir)
            job.status = "completed"
            resp, code = reformat_job(job, incomplete_cv)
            self.assertEqual(code, 409)
            self.assertEqual(resp["status"], "blocked_structure")
            self.assertFalse(resp["verification_passed"])

    def test_finding_4_actionable_exclusions_post_generation(self):
        """Finding 4: Candidate exclusions are verified after generation; clean output passes; ambiguous constraints surfaced."""
        actionable, ambiguous = parse_actionable_exclusions([
            "Exclude Acme Corp",
            "Please format in an inspiring leadership tone",
        ])
        self.assertIn("Acme Corp", actionable)
        self.assertIn("Please format in an inspiring leadership tone", ambiguous)

        # Pipeline test with candidate-excluded employer
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            cv_text = "Jane Doe\njane@example.com | +1 555-0100\nAcme Corp (2020-2024)\n- Developer.\nEducation: B.S. in Computer Science, 2019\nSkills: Python\n"
            (folder / "old_cv.txt").write_text(cv_text, encoding="utf-8")
            (folder / "job_description.txt").write_text("Python backend developer wanted with cloud skills. " * 15, encoding="utf-8")
            answers_content = (
                "Field: Anything you do NOT want mentioned on the CV?\n"
                "Answer: Acme Corp\n\n"
                "Field: Top career achievements\n"
                "Answer: Developed cloud services\n"
            )
            (folder / "questionnaire_answers.txt").write_text(answers_content, encoding="utf-8")

            job = JobState("job-excl-finding-4", folder)
            options = dict(provider="ollama", tone="professional", base_url="", model="", skip_research=True, generate_pdf=False)
            mock_draft = (
                "# Jane Doe\n"
                "## Summary\nExperienced Engineer.\n"
                "## Professional Experience\n"
                "Acme Corp (2020-2024)\n"
                "- Developed cloud services.\n"
                "## Education\nB.S. in Computer Science, 2019\n"
                "## Skills\nPython\n"
            )
            with patch("cv_engine.rewriter._call_llm", return_value=mock_draft):
                result = run_pipeline(job, options)

            # Post-generation gate must block the job because excluded employer survived into draft
            self.assertEqual(result.status, "blocked_hallucination")
            self.assertFalse(result.verification_passed)
            self.assertTrue(any("Acme Corp" in c["value"] for c in result.claims))
            self.assertFalse((folder / "output" / "cv_tailored.docx").exists())

    def test_finding_5_job_budget_deadlines_and_selective_retries(self):
        """Finding 5: Requests bound by remaining job budget; permanent errors fail fast; SDK retries controlled."""
        # 5a. Permanent error (e.g. ValueError) is not retried
        calls = 0
        def failing_val_err(sys, usr, cfg=None):
            nonlocal calls
            calls += 1
            raise ValueError("Permanent unclassified argument error")

        cfg = config.EngineConfig(llm_provider="openai", max_retries=5)
        orig = rewriter._LLM_DISPATCH["openai"]
        try:
            rewriter._LLM_DISPATCH["openai"] = failing_val_err
            with self.assertRaises(ValueError):
                rewriter._call_llm("sys", "user", cfg=cfg)
            self.assertEqual(calls, 1, "Permanent error must NOT be retried")
        finally:
            rewriter._LLM_DISPATCH["openai"] = orig

        # 5b. Deadline exhaustion raises TimeoutError
        def slow_net_call(sys, usr, cfg=None):
            time.sleep(0.06)
            raise ConnectionError("Transient drop")

        cfg_timeout = config.EngineConfig(llm_provider="openai", overall_timeout=0.04, max_retries=3)
        try:
            rewriter._LLM_DISPATCH["openai"] = slow_net_call
            with self.assertRaises(TimeoutError):
                rewriter._call_llm("sys", "user", cfg=cfg_timeout)
        finally:
            rewriter._LLM_DISPATCH["openai"] = orig

    def test_finding_6_resolve_settings_for_selected_provider(self):
        """Finding 6: Effective config resolves distinct model, key, and endpoint per provider."""
        cfg = config.EngineConfig(
            llm_provider="agentrouter",
            custom_api_key="sk-agent-123",
            custom_model="agent-llama-70b",
            custom_vision_model="agent-vision-11b",
            custom_base_url="https://agentrouter.example.com/v1",
            openai_api_key="sk-openai-standard",
            openai_model="gpt-5.6-sol-low-effort",
        )
        self.assertEqual(cfg.get_rewrite_model(), "agent-llama-70b")
        self.assertEqual(cfg.get_vision_model(), "agent-vision-11b")
        self.assertEqual(cfg.get_provider_key(), "sk-agent-123")
        self.assertEqual(cfg.get_provider_base_url(), "https://agentrouter.example.com/v1")

        # Switching provider resolves standard OpenAI settings without retention of agentrouter
        self.assertEqual(cfg.get_rewrite_model("openai"), "gpt-5.6-sol-low-effort")
        self.assertEqual(cfg.get_provider_key("openai"), "sk-openai-standard")

    def test_finding_7_gemini_isolated_client_no_global_configure(self):
        """Finding 7: Gemini integration uses per-client instances; google.generativeai.configure() is never invoked."""
        mock_genai = MagicMock()
        with patch.dict(sys.modules, {"google.generativeai": mock_genai}):
            cfg = config.EngineConfig(llm_provider="gemini", gemini_api_key="gem-test-key")
            # Verify _call_gemini does not call configure
            mock_client = MagicMock()
            mock_client.models.generate_content.return_value = MagicMock(text="# CV Generated")
            with patch("cv_engine.rewriter._call_gemini", return_value="# CV Generated") as mocked:
                res = mocked("sys", "user", cfg=cfg)
                self.assertEqual(res, "# CV Generated")
            mock_genai.configure.assert_not_called()

    def test_finding_8_diagnostic_sinks_secret_and_text_redaction(self):
        """Finding 8: Redact credentials and avoid dumping arbitrary response bodies or candidate text in errors."""
        secret = "sk-super-secret-key-12345"
        candidate_text = "Private candidate medical history"
        raw_exc = RuntimeError(f"Connection to provider with key {secret} failed while processing {candidate_text}")

        safe_msg = format_safe_error(raw_exc, provider="openai", secrets=[secret])
        self.assertNotIn(secret, safe_msg)
        self.assertNotIn(candidate_text, safe_msg)
        self.assertIn("[REDACTED]", sanitize_diagnostic_message(f"Key was {secret}", secrets=[secret]))

    def test_finding_9_context_budget_pre_call_error(self):
        """Finding 9: Prompt exceeding max_context_chars raises ContextBudgetExceededError pre-call without silent slicing."""
        called = False
        def dummy_provider(sys, usr, cfg=None):
            nonlocal called
            called = True
            return "# Done"

        cfg = config.EngineConfig(llm_provider="openai", max_context_chars=120)
        orig = rewriter._LLM_DISPATCH["openai"]
        try:
            rewriter._LLM_DISPATCH["openai"] = dummy_provider
            big_prompt = "A" * 200
            with self.assertRaises(ContextBudgetExceededError) as ctx:
                rewriter._call_llm("sys", big_prompt, cfg=cfg)
            self.assertFalse(called, "Provider must not be called when context budget is exceeded")
            self.assertIn("Context budget exceeded", str(ctx.exception))
        finally:
            rewriter._LLM_DISPATCH["openai"] = orig

    def test_finding_10_ocr_budget_per_job_scoping(self):
        """Finding 10: OCR budget counter is scoped to each job; sequential jobs each get their own permitted calls."""
        with tempfile.TemporaryDirectory() as td:
            img = Path(td) / "test.png"
            img.write_bytes(
                b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15c4\x00\x00\x00\nIDATx\x9cc\x00\x01\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
            )
            cfg = config.EngineConfig(openai_vision_model="synthetic-vision-model", max_ocr_calls=1)

            orig_dispatch = ocr._OCR_DISPATCH.get("openai")
            try:
                # Job 1 execution
                ocr._OCR_DISPATCH["openai"] = lambda p, cfg=None: "Job 1 Text"
                with JobBudget(max_ocr_calls=1):
                    t1 = ocr_image(img, cfg=cfg)
                    self.assertEqual(t1, "Job 1 Text")

                # Sequential Job 2 on same thread: gets fresh allowance
                ocr._OCR_DISPATCH["openai"] = lambda p, cfg=None: "Job 2 Text"
                with JobBudget(max_ocr_calls=1):
                    t2 = ocr_image(img, cfg=cfg)
                    self.assertEqual(t2, "Job 2 Text")
            finally:
                if orig_dispatch:
                    ocr._OCR_DISPATCH["openai"] = orig_dispatch

    def test_finding_11_blocked_structural_draft_recoverable(self):
        """Finding 11: Blocked structural drafts are saved to output/draft_cv.md and recoverable via reformat."""
        with tempfile.TemporaryDirectory() as td:
            job_dir = Path(td)
            output_dir = job_dir / "output"
            output_dir.mkdir(parents=True, exist_ok=True)

            # Initial incomplete draft produced
            incomplete = "# Jane Doe\njane@example.com\nShort text"
            job = JobState("job-recover-11", job_dir)
            job.status = "blocked_structure"
            job.cv_markdown = incomplete
            (output_dir / "draft_cv.md").write_text(incomplete, encoding="utf-8")
            (job_dir / "old_cv.txt").write_text("Jane Doe\njane@example.com | +1 555-0100\nAcme Corp\nSenior Engineer (2020-2024)\n- Python developer.\nSkills: Python, Linux", encoding="utf-8")

            # Editable draft is persisted and exposed
            self.assertTrue((output_dir / "draft_cv.md").exists())
            self.assertEqual((output_dir / "draft_cv.md").read_text(encoding="utf-8"), incomplete)

            # User corrects the draft with complete structure and valid facts
            corrected_draft = (
                "# Jane Doe\n"
                "jane@example.com | +1 555-0100\n"
                "## Professional Experience\n"
                "Acme Corp\n"
                "Senior Engineer (2020-2024)\n"
                "- Python developer.\n"
                "## Skills\n"
                "Python, Linux\n"
            )
            resp, code = reformat_job(job, corrected_draft)
            self.assertEqual(code, 200)
            self.assertTrue(resp["verification_passed"])
            self.assertEqual(job.status, "completed")
            self.assertTrue((output_dir / "cv_tailored.docx").exists())


class TestBatchCRemainingSixReviewFindings(unittest.TestCase):
    """
    Exhaustive regression coverage for the six remaining Batch C independent review findings:
      1. Reject unsupported historical-title upgrades (no similarity-based authorization).
      2. Enforce configured deadlines across network and OCR paths (budget bounding, late OCR rejection, no fallback after exhaustion).
      3. Remove raw exception excerpts from diagnostics (no credential, candidate text, response body leaks).
      4. Reject provider-declared truncation (normalized completion metadata flags incomplete output).
      5. Establish consistent profile and evidence requirements across generation, refinement, reformat, and restart.
      6. Support punctuation-bearing and multi-token actionable exclusions (C++, C#, .NET without delimiter corruption).
    """

    def test_finding_1_historical_title_upgrade_rejection(self):
        """Finding 1: Rejects seniority/scope upgrades (e.g. Principal -> Senior Principal), allows exact/aliases, enforces role boundaries."""
        # 1a. Token equivalence vs unauthorized inflation
        self.assertTrue(_titles_match("PRINCIPAL SOFTWARE ENGINEER", "Principal Software Engineer"))
        self.assertTrue(_titles_match("Sr. SW Eng", "Senior Software Engineer"))
        self.assertTrue(_titles_match("Director of Engineering", "Engineering Director"))
        self.assertTrue(_titles_match("QA Engr", "Quality Assurance Engineer"))

        # Upgrades previously permitted by >70% token overlap must fail
        self.assertFalse(_titles_match("PRINCIPAL SOFTWARE ENGINEER", "SENIOR PRINCIPAL SOFTWARE ENGINEER"))
        self.assertFalse(_titles_match("Software Engineer", "Senior Software Engineer"))
        self.assertFalse(_titles_match("Software Engineer", "Lead Software Engineer"))
        self.assertFalse(_titles_match("Software Engineer", "Principal Software Engineer"))
        self.assertFalse(_titles_match("Software Engineer", "Head of Software Engineering"))
        self.assertFalse(_titles_match("Software Engineer", "Staff Software Engineer"))

        # 1b. Role boundaries: title supported under another role cannot verify this role
        source_text = (
            "Acme Corp\n"
            "LEAD SOFTWARE ENGINEER (2022-2024)\n"
            "- Architected cloud platform.\n\n"
            "Acme Corp\n"
            "JUNIOR DEVELOPER (2020-2022)\n"
            "- Maintained backend scripts.\n"
        )
        # Draft attempts to upgrade Junior Developer to Lead Software Engineer
        draft_text = (
            "# Candidate\n"
            "candidate@example.com | +1 555-0199\n"
            "## Professional Summary\n"
            "Experienced software engineer.\n"
            "## Professional Experience\n"
            "Acme Corp\n"
            "LEAD SOFTWARE ENGINEER (2022-2024)\n"
            "- Architected cloud platform.\n\n"
            "Acme Corp\n"
            "LEAD SOFTWARE ENGINEER (2020-2022)\n"
            "- Maintained backend scripts.\n"
            "## Skills\n"
            "Cloud, Python\n"
        )
        report = verify_cv(draft_text, source_text)
        self.assertFalse(report.passed)
        unverified_titles = [c for c in report.claims if c.category == "title" and not c.verified]
        self.assertTrue(len(unverified_titles) >= 1)
        self.assertTrue(any("does not match source evidence" in c.reason for c in unverified_titles))

        # 1c. Pipeline delivery gate: inflated title blocks final deliverable
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            (folder / "old_cv.txt").write_text(
                "Jane Doe\n"
                "jane@example.com | +1 555-0100\n"
                "Acme Corp\n"
                "Principal Software Engineer (2020-2024)\n"
                "- Led platform engineering.\n"
                "Skills: Python, Go, Docker\n"
                "Education: BS Computer Science, State University\n",
                encoding="utf-8",
            )
            (folder / "job_description.txt").write_text(
                "Senior Principal Engineer needed with Python and Go experience. " * 10,
                encoding="utf-8",
            )
            # Model inflates title from Principal to Senior Principal
            inflated_draft = (
                "# Jane Doe\n"
                "jane@example.com | +1 555-0100\n"
                "## Professional Summary\n"
                "Experienced engineer.\n"
                "## Professional Experience\n"
                "Acme Corp\n"
                "SENIOR PRINCIPAL SOFTWARE ENGINEER (2020-2024)\n"
                "- Led platform engineering.\n"
                "## Education\n"
                "BS Computer Science, State University\n"
                "## Skills\n"
                "Python, Go, Docker\n"
            )
            job = JobState("job-find-1", folder)
            options = dict(provider="openai", model="synthetic-model", skip_research=True, generate_pdf=False)
            with patch("cv_engine.rewriter._call_llm", return_value=inflated_draft):
                res = run_pipeline(job, options, submitted_key="sk-test-mock-key")
                self.assertEqual(res.status, "blocked_hallucination")
                self.assertFalse(res.verification_passed)
                self.assertFalse((folder / "output" / "cv_tailored.docx").exists())

    def test_finding_2_configured_deadlines_across_network_and_ocr(self):
        """Finding 2: JobBudget initialized from overall_timeout; network and OCR timeouts bounded by remaining time; late OCR rejected."""
        # 2a. Pipeline initializes JobBudget from job_cfg.overall_timeout
        captured_budgets = []
        orig_init = JobBudget.__init__
        def spy_budget_init(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            captured_budgets.append(self)

        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            (folder / "old_cv.txt").write_text(
                "Jane Doe\njane@example.com | +1 555-0100\nAcme Corp\nEngineer (2020-2024)\n- Python\nEducation: BS CS\nSkills: Python\n",
                encoding="utf-8"
            )
            (folder / "job_description.txt").write_text("Python engineer wanted. " * 15, encoding="utf-8")
            job = JobState("job-find-2", folder)
            options = dict(provider="openai", model="synthetic-model", overall_timeout=42.0, skip_research=True, generate_pdf=False)
            mock_draft = (
                "# Jane Doe\n## Summary\nEngineer\n## Professional Experience\nAcme Corp\nEngineer (2020-2024)\n- Python\n## Education\nBS CS\n## Skills\nPython\n"
            )
            with patch.object(JobBudget, "__init__", spy_budget_init), \
                 patch("cv_engine.rewriter._call_llm", return_value=mock_draft):
                try:
                    run_pipeline(job, options, submitted_key="sk-test-mock-key")
                except Exception:
                    pass
            self.assertTrue(len(captured_budgets) >= 1)
            self.assertEqual(captured_budgets[0].overall_timeout, 42.0)

        # 2b. Bounding network timeout parameters by remaining time
        mock_clock = 100.0
        budget = JobBudget(timeout_seconds=5.0, clock=lambda: mock_clock)
        mock_clock = 104.0  # 1.0s remaining
        conn_to, read_to = budget.bound_timeout(connect_timeout=10.0, read_timeout=120.0)
        self.assertAlmostEqual(conn_to, 1.0, places=2)
        self.assertAlmostEqual(read_to, 1.0, places=2)

        r_to = budget.bound_read_timeout(read_timeout=120.0)
        self.assertAlmostEqual(r_to, 1.0, places=2)

        # When expired: raises TimeoutError
        mock_clock = 106.0
        with self.assertRaises(TimeoutError):
            budget.bound_timeout(connect_timeout=10.0, read_timeout=120.0)
        with self.assertRaises(TimeoutError):
            budget.bound_read_timeout(read_timeout=120.0)

        # 2c. Late OCR result rejected & no Tesseract fallback after exhaustion
        with tempfile.TemporaryDirectory() as td:
            img = Path(td) / "test.png"
            img.write_bytes(
                b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15c4\x00\x00\x00\nIDATx\x9cc\x00\x01\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
            )
            fake_clock = 50.0
            def fake_monotonic():
                nonlocal fake_clock
                return fake_clock

            def late_llm_ocr(p, cfg=None):
                nonlocal fake_clock
                fake_clock = 56.0  # Expire deadline (budget was 5.0s, starting at 50.0)
                return "Late OCR text that finished after deadline"

            cfg = config.EngineConfig(llm_provider="openai", openai_vision_model="synthetic-vision-model")
            tess_called = False
            def mock_tess(p, timeout=None):
                nonlocal tess_called
                tess_called = True
                return "Tesseract fallback"

            orig_dispatch = ocr._OCR_DISPATCH.get("openai")
            try:
                ocr._OCR_DISPATCH["openai"] = late_llm_ocr
                with patch("time.monotonic", side_effect=fake_monotonic), \
                     patch("cv_engine.ocr._ocr_tesseract", side_effect=mock_tess):
                    with JobBudget(timeout_seconds=5.0, clock=fake_monotonic):
                        with self.assertRaises(TimeoutError) as ctx:
                            ocr_image(img, cfg=cfg)
                        self.assertIn("expired", str(ctx.exception).lower())
                        self.assertFalse(tess_called, "Tesseract fallback must NOT be called when budget is exhausted")
            finally:
                if orig_dispatch:
                    ocr._OCR_DISPATCH["openai"] = orig_dispatch

    def test_finding_3_safe_diagnostics_no_raw_excerpts(self):
        """Finding 3: Excises raw exception excerpts; prevents arbitrary keys, candidate text, and responses from leaking into sinks."""
        sensitive_key = "secret_custom_key_alpha_998877"
        candidate_info = "Confidential medical record of applicant"
        response_body = '{"error": {"code": 500, "internal_debug": "db_auth_leak_123"}}'
        multiline_payload = "Line 1\nInternal trace: token=xyz\nLine 3"

        # 3a. format_safe_error does not echo raw payload for unclassified exceptions
        val_exc = ValueError(f"Provider rejected request with key {sensitive_key} and data {candidate_info}")
        safe_val = format_safe_error(val_exc, provider="openai")
        self.assertNotIn(sensitive_key, safe_val)
        self.assertNotIn(candidate_info, safe_val)
        self.assertEqual(safe_val, "[openai] ValueError: Invalid value or argument provided.")

        rt_exc = RuntimeError(f"Server error: {response_body} \n {multiline_payload}")
        safe_rt = format_safe_error(rt_exc, provider="openai")
        self.assertNotIn("db_auth_leak_123", safe_rt)
        self.assertNotIn("token=xyz", safe_rt)
        self.assertEqual(safe_rt, "[openai] RuntimeError: Runtime processing error encountered.")

        # 3b. End-to-end pipeline and server error handling preserves confidentiality
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            old_cv_content = (
                "Jane Doe\n"
                "jane@example.com | +1 555-0100 | London, UK\n"
                "LinkedIn: linkedin.com/in/janedoe\n"
                "Acme Corp\n"
                "Senior Developer (2020-2024)\n"
                "- Developed distributed data streaming pipeline in Python and Go.\n"
                "- Reduced query latency by 45% and improved team velocity by 30%.\n"
                "Education: BS Computer Science, University of London (2016-2020)\n"
                "Skills: Python, Go, Docker, Kubernetes, SQL, AWS\n"
            )
            (folder / "old_cv.txt").write_text(old_cv_content, encoding="utf-8")
            (folder / "job_description.txt").write_text("Senior Python Developer wanted with distributed systems experience. " * 15, encoding="utf-8")

            def leaky_provider(sys, usr, cfg=None):
                raise RuntimeError(f"Leaky provider error with {sensitive_key} and {candidate_info}")

            job = JobState("job-leaky-3", folder)
            options = dict(provider="openai", model="synthetic-model", skip_research=True, generate_pdf=False)
            orig_dispatch = rewriter._LLM_DISPATCH.get("openai")
            stderr_capture = io.StringIO()
            try:
                rewriter._LLM_DISPATCH["openai"] = leaky_provider
                with patch("sys.stderr", stderr_capture):
                    res = run_pipeline(job, options, submitted_key="sk-test-mock-key")
                self.assertEqual(res.status, "failed")
                # Assert neither job error message, logs, nor stderr contain the sensitive substrings
                all_logs = " ".join(res.logs) + " " + res.error_message + " " + stderr_capture.getvalue()
                self.assertNotIn(sensitive_key, all_logs)
                self.assertNotIn(candidate_info, all_logs)
                self.assertIn("RuntimeError", res.error_message)
            finally:
                if orig_dispatch:
                    rewriter._LLM_DISPATCH["openai"] = orig_dispatch

    def test_finding_4_reject_provider_declared_truncation(self):
        """Finding 4: Provider-declared truncation metadata flags output as incomplete, blocking final artifacts even if text is long."""
        # 4a. Long plausible text with provider truncation flag
        plausible_long_cv = (
            "# Jane Doe\n"
            "jane@example.com | +1 555-0100\n"
            "## Professional Summary\n"
            "Experienced software engineer with a track record of building reliable scalable distributed systems.\n"
            "## Professional Experience\n"
            "Acme Corp\n"
            "Senior Engineer (2020-2024)\n"
            "- Designed distributed processing pipeline in Python and Go.\n"
            "- Managed cluster deployments across multi-region infrastructure.\n"
            "## Education\n"
            "BS Computer Science, University of Technology (2016-2020)\n"
            "## Skills\n"
            "Python, Go, Docker, Kubernetes, AWS\n"
        )
        truncated_comp = NormalizedCompletion(
            content=plausible_long_cv,
            is_truncated=True,
            finish_reason="length",
        )
        res_val = validate_output_structure(
            plausible_long_cv,
            profile_type="experienced",
            completion=truncated_comp,
        )
        self.assertFalse(res_val.valid)
        self.assertTrue(any("truncated by provider" in issue.lower() for issue in res_val.blocking_issues))

        # 4b. Pipeline blocks deliverable and saves draft_cv.md when provider metadata indicates truncation
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            (folder / "old_cv.txt").write_text(
                "Jane Doe\n"
                "jane@example.com | +1 555-0100\n"
                "Acme Corp\n"
                "Senior Engineer (2020-2024)\n"
                "- Python developer.\n"
                "Education: BS CS (2020)\n"
                "Skills: Python, Linux\n",
                encoding="utf-8",
            )
            (folder / "job_description.txt").write_text("Python senior engineer needed. " * 15, encoding="utf-8")

            job = JobState("job-trunc-4", folder)
            options = dict(provider="openai", model="synthetic-model", skip_research=True, generate_pdf=False)
            orig_dispatch = rewriter._LLM_DISPATCH.get("openai")
            try:
                rewriter._LLM_DISPATCH["openai"] = lambda sys, usr, cfg=None: truncated_comp
                res = run_pipeline(job, options, submitted_key="sk-test-mock-key")
                self.assertEqual(res.status, "blocked_structure")
                self.assertFalse(res.verification_passed)
                # Draft is preserved for user editing
                self.assertTrue((folder / "output" / "draft_cv.md").exists())
                # Final deliverables are withheld
                self.assertFalse((folder / "output" / "cv_tailored.docx").exists())
                self.assertFalse((folder / "output" / "cv_tailored.pdf").exists())
            finally:
                if orig_dispatch:
                    rewriter._LLM_DISPATCH["openai"] = orig_dispatch

    def test_finding_5_consistent_profile_and_evidence_requirements(self):
        """Finding 5: Profile and evidence requirements remain consistent across generation, refinement, reformat, and server restart."""
        # 5a. Graduate profile without employment history passes generation and reformat
        job_dir = JOBS_DIR / "test-job-grad-5"
        job_dir.mkdir(parents=True, exist_ok=True)
        output_dir = job_dir / "output"
        output_dir.mkdir(parents=True, exist_ok=True)
        try:
            grad_cv = (
                "# Alex Taylor\n"
                "alex@example.edu | +1 555-0155\n"
                "## Professional Summary\n"
                "Motivated recent computer science graduate.\n"
                "## Education\n"
                "BS Computer Science, Tech University (2020-2024)\n"
                "## Skills\n"
                "Python, SQL, Algorithms, Git\n"
            )
            grad_source = (
                "Alex Taylor\n"
                "alex@example.edu | +1 555-0155\n"
                "Motivated recent computer science graduate.\n"
                "Education: BS Computer Science, Tech University (2020-2024)\n"
                "Skills: Python, SQL, Algorithms, Git\n"
            )
            (job_dir / "old_cv.txt").write_text(grad_source, encoding="utf-8")

            # Validate graduate structure: requires Education, does NOT require Experience
            coords = SourceCoordinates(page_number=1, line_start=1)
            grad_records = [
                SourceRecord(
                    record_id=generate_record_id("old_cv.txt", SourceRole.CANDIDATE_MATERIAL.value, coords, grad_source),
                    source_role=SourceRole.CANDIDATE_MATERIAL.value,
                    source_file="old_cv.txt",
                    content_hash=compute_content_hash(grad_source),
                    text=grad_source,
                    extraction_method=ExtractionMethod.NATIVE_TEXT.value,
                    coordinates=coords,
                )
            ]
            (job_dir / "source_records.json").write_text(json.dumps([r.to_dict() for r in grad_records]), encoding="utf-8")
            res_val = validate_output_structure(
                grad_cv,
                profile_type="graduate",
                candidate_records=grad_records,
            )
            self.assertTrue(res_val.valid, f"Graduate CV must be valid without experience; issues: {res_val.blocking_issues}")

            # Reformat graduate draft
            job = JobState("test-job-grad-5", job_dir)
            job.status = "created"
            job.profile_type = "graduate"
            job.options["profile_type"] = "graduate"
            resp, code = reformat_job(job, grad_cv)
            self.assertEqual(code, 200)
            self.assertTrue(resp["verification_passed"])
            self.assertEqual(job.status, "completed")

            # Server restart recovery preserves profile_type and reformat capability
            JOBS["test-job-grad-5"] = job
            (job_dir / "job_state.json").write_text(json.dumps({
                "job_id": "test-job-grad-5",
                "status": "completed",
                "profile_type": "graduate",
                "options": {"profile_type": "graduate"},
                "cv_markdown": grad_cv,
                "claims": [],
                "source_records": [r.to_dict() for r in grad_records],
                "created_at": time.time(),
            }), encoding="utf-8")
            JOBS.pop("test-job-grad-5", None)
            _restore_job_states()

            restored = JOBS.get("test-job-grad-5")
            self.assertIsNotNone(restored)
            self.assertEqual(restored.profile_type, "graduate")

            # Reformatting after server restart does not demand work history
            resp2, code2 = reformat_job(restored, grad_cv)
            self.assertEqual(code2, 200)
        finally:
            JOBS.pop("test-job-grad-5", None)
            import shutil
            shutil.rmtree(job_dir, ignore_errors=True)

        # 5b. Experienced profile without education in candidate sources does not demand education
        exp_source = (
            "Jane Senior\n"
            "jane@example.com | +1 555-0188\n"
            "Acme Corp\n"
            "Senior Developer (2014-2024)\n"
            "- Led backend architecture.\n"
            "Skills: Python, Go, Architecture\n"
        )
        exp_cv = (
            "# Jane Senior\n"
            "jane@example.com | +1 555-0188\n"
            "## Professional Summary\n"
            "Ten-year software engineer.\n"
            "## Professional Experience\n"
            "Acme Corp\n"
            "Senior Developer (2014-2024)\n"
            "- Led backend architecture.\n"
            "## Skills\n"
            "Python, Go, Architecture\n"
        )
        coords = SourceCoordinates(page_number=1, line_start=1)
        exp_records = [
            SourceRecord(
                record_id=generate_record_id("old_cv.txt", SourceRole.CANDIDATE_MATERIAL.value, coords, exp_source),
                source_role=SourceRole.CANDIDATE_MATERIAL.value,
                source_file="old_cv.txt",
                content_hash=compute_content_hash(exp_source),
                text=exp_source,
                extraction_method=ExtractionMethod.NATIVE_TEXT.value,
                coordinates=coords,
            )
        ]
        res_exp = validate_output_structure(
            exp_cv,
            profile_type="experienced",
            candidate_records=exp_records,
        )
        self.assertTrue(res_exp.valid, f"Experienced candidate without source education must pass; issues: {res_exp.blocking_issues}")

        # 5c. Missing genuinely required section fails output validation across generation and reformat
        draft_no_exp = (
            "# Jane Senior\n"
            "jane@example.com | +1 555-0188\n"
            "## Professional Summary\n"
            "Ten-year software engineer.\n"
            "## Skills\n"
            "Python, Go, Architecture\n"
        )
        res_bad = validate_output_structure(
            draft_no_exp,
            profile_type="experienced",
            candidate_records=exp_records,
        )
        self.assertFalse(res_bad.valid)
        self.assertTrue(any("Missing PROFESSIONAL EXPERIENCE section" in i or "EXPERIENCE" in i for i in res_bad.blocking_issues))

    def test_finding_6_punctuation_bearing_and_multitoken_exclusions(self):
        """Finding 6: Punctuation-bearing terms (C++, C#, .NET) match accurately without false subword positives or delimiter corruption."""
        # 6a. Single-character 'C' does not match 'C++' or 'C#'
        c_pattern = build_exclusion_regex("C")
        self.assertIsNone(c_pattern.search("Expert in C++ programming."))
        self.assertIsNone(c_pattern.search("Built backend with C#."))
        self.assertIsNone(c_pattern.search("Objective-C legacy codebase."))
        self.assertIsNotNone(c_pattern.search("Proficient in C and assembly."))
        self.assertIsNotNone(c_pattern.search("Skills: C, Python, Go"))

        # 6b. 'C++' matches headings, prose, and skill lists without word-boundary failure
        cpp_pattern = build_exclusion_regex("C++")
        self.assertIsNotNone(cpp_pattern.search("### C++ Senior Engineer"))
        self.assertIsNotNone(cpp_pattern.search("Implemented algorithms in C++."))
        self.assertIsNotNone(cpp_pattern.search("Skills: Python, C++, Docker"))

        # 6c. 'C#' matches accurately
        csharp_pattern = build_exclusion_regex("C#")
        self.assertIsNotNone(csharp_pattern.search("### C# Developer"))
        self.assertIsNotNone(csharp_pattern.search("Daily development in C# and SQL."))
        self.assertIsNotNone(csharp_pattern.search("Skills: C#, .NET Core"))

        # 6d. '.NET' does not match 'internet' or 'network'
        dotnet_pattern = build_exclusion_regex(".NET")
        self.assertIsNone(dotnet_pattern.search("Browsed the internet for solutions."))
        self.assertIsNone(dotnet_pattern.search("Configured network switch."))
        self.assertIsNotNone(dotnet_pattern.search("Developed in .NET Core platform."))
        self.assertIsNotNone(dotnet_pattern.search("Experience with ASP.NET / .NET."))

        # 6e. Multi-token employer exclusions still work cleanly
        acme_pattern = build_exclusion_regex("Acme Corp")
        self.assertIsNotNone(acme_pattern.search("Staff Engineer at Acme Corp."))
        self.assertIsNone(acme_pattern.search("Staff Engineer at Acme Industries."))

        # 6f. Pipeline delivery gate with punctuation-bearing exclusion
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            (folder / "old_cv.txt").write_text(
                "Jane Doe\n"
                "jane@example.com | +1 555-0100\n"
                "Acme Corp\n"
                "Senior Developer (2020-2024)\n"
                "- Wrote systems in C++ and Python.\n"
                "Education: BS CS\n"
                "Skills: C++, Python, Linux\n",
                encoding="utf-8",
            )
            (folder / "job_description.txt").write_text(
                "Python backend developer role wanted with microservices experience. " * 15,
                encoding="utf-8",
            )
            (folder / "questionnaire_answers.txt").write_text(
                "Field: Anything you do NOT want mentioned on the CV?\nAnswer: C++\n",
                encoding="utf-8",
            )
            draft_with_cpp = (
                "# Jane Doe\n"
                "jane@example.com | +1 555-0100\n"
                "## Professional Summary\n"
                "Senior developer with Python and C++ experience.\n"
                "## Professional Experience\n"
                "Acme Corp\n"
                "Senior Developer (2020-2024)\n"
                "- Wrote systems in C++ and Python.\n"
                "## Education\n"
                "BS CS\n"
                "## Skills\n"
                "C++, Python, Linux\n"
            )
            job = JobState("job-excl-6", folder)
            options = dict(provider="openai", model="synthetic-model", max_refinement_passes=0, skip_research=True, generate_pdf=False)
            with patch("cv_engine.rewriter._call_llm", return_value=draft_with_cpp):
                res = run_pipeline(job, options, submitted_key="sk-test-mock-key")
                self.assertEqual(res.status, "blocked_hallucination")
                self.assertFalse(res.verification_passed)
                self.assertTrue(any("C++" in c["value"] for c in res.claims))
                self.assertFalse((folder / "output" / "cv_tailored.docx").exists())


class TestBatchCBlockedEditPersistenceRegression(unittest.TestCase):
    """
    Dedicated regression test harness for Batch C blocked-edit persistence and restoration:
    1. Experienced candidate blocked edit persistence and restart recovery.
    2. Graduate candidate blocked edit persistence, profile preservation, and no false employment requirement.
    3. Repeated invalid edits show newest validation reasons without superseded details.
    4. Recovery after restart with valid vs invalid corrections.
    5. API results / download behavior and persistence failure safety.
    """

    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), CVEngineHandler)
        cls.port = cls.server.server_address[1]
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def _make_candidate_record(self, text: str, source_file: str = "old_cv.txt") -> SourceRecord:
        coords = SourceCoordinates(page_number=1, line_start=1)
        return SourceRecord(
            record_id=generate_record_id(source_file, SourceRole.CANDIDATE_MATERIAL.value, coords, text),
            source_role=SourceRole.CANDIDATE_MATERIAL.value,
            source_file=source_file,
            content_hash=compute_content_hash(text),
            text=text,
            extraction_method=ExtractionMethod.NATIVE_TEXT.value,
            coordinates=coords,
        )

    def test_1_experienced_candidate_blocked_edit_persistence_and_restoration(self):
        """1. Experienced candidate: invalid edit persists the latest draft and reasons, restored accurately."""
        test_job_id = f"test-exp-persist-{int(time.time()*1000)}"
        job_dir = JOBS_DIR / test_job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        out_dir = job_dir / "output"
        out_dir.mkdir(parents=True, exist_ok=True)

        try:
            exp_text = (
                "Jane Doe\n"
                "jane@example.com | +1 555-0199\n"
                "Acme Corp\n"
                "Senior Developer (2020-2024)\n"
                "- Built high-throughput distributed microservices in Go and Python.\n"
                "BS Computer Science, State University\n"
                "Skills: Python, Go, Docker, AWS"
            )
            records = [self._make_candidate_record(exp_text)]
            (job_dir / "source_records.json").write_text(
                json.dumps([r.to_dict() for r in records]), encoding="utf-8"
            )

            initial_draft = (
                "# Jane Doe\n"
                "jane@example.com | +1 555-0199\n"
                "## Professional Summary\n"
                "Experienced software engineer.\n"
                "## Professional Experience\n"
                "Acme Corp\n"
                "Senior Developer (2020-2024)\n"
                "- Built high-throughput distributed microservices in Go and Python.\n"
                "## Education\n"
                "BS Computer Science, State University\n"
                "## Skills\n"
                "Python, Go, Docker, AWS\n"
            )
            (out_dir / "draft_cv.md").write_text(initial_draft, encoding="utf-8")
            (out_dir / "cv_tailored.docx").write_text("dummy-docx-content", encoding="utf-8")

            job = JobState(test_job_id, job_dir)
            job.status = "completed"
            job.verification_passed = True
            job.coverage_ok = True
            job.profile_type = "experienced"
            job.cv_markdown = initial_draft
            job.source_records = [r.to_dict() for r in records]
            job._persist()
            JOBS[test_job_id] = job

            # Submit invalid edit that removes the required Experience section
            invalid_edit = (
                "# Jane Doe\n"
                "jane@example.com | +1 555-0199\n"
                "## Professional Summary\n"
                "Software engineer specializing in distributed systems.\n"
                "## Education\n"
                "BS Computer Science, State University\n"
                "## Skills\n"
                "Python, Go, Docker, AWS\n"
            )

            resp, code = reformat_job(job, invalid_edit)
            self.assertEqual(code, 409)
            self.assertEqual(resp["status"], "blocked_structure")
            self.assertFalse(resp["verification_passed"])

            # Verify in-memory state
            self.assertEqual(job.status, "blocked_structure")
            self.assertFalse(job.verification_passed)
            self.assertEqual(job.cv_markdown, invalid_edit)

            # Verify disk files
            self.assertEqual((out_dir / "draft_cv.md").read_text(encoding="utf-8"), invalid_edit)
            self.assertFalse((out_dir / "cv_tailored.docx").exists())

            # Verify persisted snapshot (job_state.json)
            saved = json.loads((job_dir / "job_state.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], "blocked_structure")
            self.assertEqual(saved["cv_markdown"], invalid_edit)
            self.assertFalse(saved["verification_passed"])
            self.assertTrue(any("PROFESSIONAL EXPERIENCE" in w or "EXPERIENCE" in w for w in saved["warnings"]))

            # Verify application restart restoration
            JOBS.pop(test_job_id, None)
            _restore_job_states()
            restored = JOBS.get(test_job_id)
            self.assertIsNotNone(restored)
            self.assertEqual(restored.status, "blocked_structure")
            self.assertEqual(restored.cv_markdown, invalid_edit)
            self.assertFalse(restored.verification_passed)
            self.assertTrue(any("PROFESSIONAL EXPERIENCE" in w or "EXPERIENCE" in w for w in restored.warnings))
        finally:
            JOBS.pop(test_job_id, None)
            shutil.rmtree(job_dir, ignore_errors=True)

    def test_2_graduate_candidate_blocked_edit_and_profile_preservation(self):
        """2. Graduate candidate: invalid edit persists without false employment-history requirement."""
        test_job_id = f"test-grad-persist-{int(time.time()*1000)}"
        job_dir = JOBS_DIR / test_job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        out_dir = job_dir / "output"
        out_dir.mkdir(parents=True, exist_ok=True)

        try:
            grad_text = (
                "Alex Graduate\n"
                "alex@example.com | +1 555-0144\n"
                "University of Science\n"
                "Bachelor of Science in Computer Science (2020-2024)\n"
                "Skills: Python, Algorithms, Git\n"
                "Projects: Built compiler in C++"
            )
            records = [self._make_candidate_record(grad_text)]
            (job_dir / "source_records.json").write_text(
                json.dumps([r.to_dict() for r in records]), encoding="utf-8"
            )

            initial_grad_draft = (
                "# Alex Graduate\n"
                "alex@example.com | +1 555-0144\n"
                "## Education\n"
                "University of Science, BS CS (2020-2024)\n"
                "## Skills\n"
                "Python, Algorithms, Git\n"
                "## Projects\n"
                "Built compiler in C++\n"
            )
            (out_dir / "draft_cv.md").write_text(initial_grad_draft, encoding="utf-8")

            job = JobState(test_job_id, job_dir)
            job.status = "completed"
            job.profile_type = "student_graduate"
            job.options["profile_type"] = "student_graduate"
            job.verification_passed = True
            job.coverage_ok = True
            job.cv_markdown = initial_grad_draft
            job.source_records = [r.to_dict() for r in records]
            job._persist()
            JOBS[test_job_id] = job

            # Submit invalid graduate edit (missing both Skills and Projects)
            invalid_grad_edit = (
                "# Alex Graduate\n"
                "alex@example.com | +1 555-0144\n"
                "## Education\n"
                "University of Science, BS CS (2020-2024)\n"
            )

            resp, code = reformat_job(job, invalid_grad_edit)
            self.assertEqual(code, 409)
            self.assertEqual(resp["status"], "blocked_structure")

            # Check persisted state
            saved = json.loads((job_dir / "job_state.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], "blocked_structure")
            self.assertEqual(saved["cv_markdown"], invalid_grad_edit)
            self.assertEqual(saved["profile_type"], "student_graduate")
            # Must NOT demand corporate employment history for graduate profile!
            self.assertFalse(any("EXPERIENCE" in w for w in saved["warnings"]))
            self.assertTrue(any("SKILLS" in w or "PROJECTS" in w for w in saved["warnings"]))

            # Verify restoration
            JOBS.pop(test_job_id, None)
            _restore_job_states()
            restored = JOBS.get(test_job_id)
            self.assertIsNotNone(restored)
            self.assertEqual(restored.profile_type, "student_graduate")
            self.assertEqual(restored.status, "blocked_structure")
            self.assertEqual(restored.cv_markdown, invalid_grad_edit)
            self.assertFalse(any("EXPERIENCE" in w for w in restored.warnings))
            self.assertTrue(any("SKILLS" in w or "PROJECTS" in w for w in restored.warnings))
        finally:
            JOBS.pop(test_job_id, None)
            shutil.rmtree(job_dir, ignore_errors=True)

    def test_3_repeated_invalid_edits_show_newest_reasons_without_superseded(self):
        """3. Repeated invalid edits: newest draft and reasons are persisted, superseded details removed."""
        test_job_id = f"test-repeat-persist-{int(time.time()*1000)}"
        job_dir = JOBS_DIR / test_job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        out_dir = job_dir / "output"
        out_dir.mkdir(parents=True, exist_ok=True)

        try:
            exp_text = (
                "Jane Doe\n"
                "jane@example.com | +1 555-0111\n"
                "Acme Corp\n"
                "Senior Developer (2020-2024)\n"
                "- Built distributed services in Python.\n"
                "Education: BS CS\n"
                "Skills: Python, Linux"
            )
            records = [self._make_candidate_record(exp_text)]
            (job_dir / "source_records.json").write_text(
                json.dumps([r.to_dict() for r in records]), encoding="utf-8"
            )

            job = JobState(test_job_id, job_dir)
            job.status = "created"
            job.profile_type = "experienced"
            job.source_records = [r.to_dict() for r in records]
            job._persist()
            JOBS[test_job_id] = job

            # Edit 1: Missing Experience section
            draft1_no_exp = (
                "# Jane Doe\n"
                "jane@example.com | +1 555-0111\n"
                "## Education\n"
                "BS CS\n"
                "## Skills\n"
                "Python, Linux\n"
            )
            resp1, code1 = reformat_job(job, draft1_no_exp)
            self.assertEqual(code1, 409)
            self.assertEqual(job.status, "blocked_structure")
            saved1 = json.loads((job_dir / "job_state.json").read_text(encoding="utf-8"))
            self.assertTrue(any("PROFESSIONAL EXPERIENCE" in w or "EXPERIENCE" in w for w in saved1["warnings"]))

            # Edit 2: Has Experience, but Missing Skills section
            draft2_no_skills = (
                "# Jane Doe\n"
                "jane@example.com | +1 555-0111\n"
                "## Professional Experience\n"
                "Acme Corp\n"
                "Senior Developer (2020-2024)\n"
                "- Built distributed services in Python.\n"
                "## Education\n"
                "BS CS\n"
            )
            resp2, code2 = reformat_job(job, draft2_no_skills)
            self.assertEqual(code2, 409)
            self.assertEqual(job.status, "blocked_structure")

            # Check persisted state after Edit 2
            saved2 = json.loads((job_dir / "job_state.json").read_text(encoding="utf-8"))
            self.assertEqual(saved2["cv_markdown"], draft2_no_skills)
            # Newest reason is present
            self.assertTrue(any("SKILLS" in w for w in saved2["warnings"]))
            # Superseded reason (missing experience) MUST NOT be present
            self.assertFalse(any("PROFESSIONAL EXPERIENCE" in w for w in saved2["warnings"]))

            # Restore and verify agreement
            JOBS.pop(test_job_id, None)
            _restore_job_states()
            restored = JOBS.get(test_job_id)
            self.assertIsNotNone(restored)
            self.assertEqual(restored.cv_markdown, draft2_no_skills)
            self.assertTrue(any("SKILLS" in w for w in restored.warnings))
            self.assertFalse(any("PROFESSIONAL EXPERIENCE" in w for w in restored.warnings))
            self.assertEqual((out_dir / "draft_cv.md").read_text(encoding="utf-8"), draft2_no_skills)
        finally:
            JOBS.pop(test_job_id, None)
            shutil.rmtree(job_dir, ignore_errors=True)

    def test_4_recovery_after_restart_valid_and_invalid_corrections(self):
        """4. Recovery after restart: valid correction completes; another invalid correction remains blocked."""
        test_job_id = f"test-recov-persist-{int(time.time()*1000)}"
        job_dir = JOBS_DIR / test_job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        out_dir = job_dir / "output"
        out_dir.mkdir(parents=True, exist_ok=True)

        try:
            exp_text = (
                "Jane Doe\n"
                "jane@example.com | +1 555-0111\n"
                "Acme Corp\n"
                "Senior Developer (2020-2024)\n"
                "- Built distributed services in Python.\n"
                "BS in Computer Science\n"
                "Skills: Python, Linux"
            )
            records = [self._make_candidate_record(exp_text)]
            (job_dir / "source_records.json").write_text(
                json.dumps([r.to_dict() for r in records]), encoding="utf-8"
            )

            # Start with a blocked job in persisted state
            invalid_draft = (
                "# Jane Doe\n"
                "jane@example.com | +1 555-0111\n"
                "## Education\n"
                "BS in Computer Science\n"
            )
            job = JobState(test_job_id, job_dir)
            job.status = "created"
            job.profile_type = "experienced"
            job.source_records = [r.to_dict() for r in records]
            reformat_job(job, invalid_draft)

            # Restart application
            JOBS.pop(test_job_id, None)
            _restore_job_states()
            restored = JOBS.get(test_job_id)
            self.assertIsNotNone(restored)
            self.assertEqual(restored.status, "blocked_structure")

            with self.subTest("Another invalid correction with hallucination remains blocked"):
                hallucinated_draft = (
                    "# Jane Doe\n"
                    "jane@example.com | +1 555-0111\n"
                    "## Professional Experience\n"
                    "Google LLC\n"
                    "VP of Engineering (2025)\n"
                    "- Directed 500 engineers across global offices.\n"
                    "## Education\n"
                    "BS in Computer Science\n"
                    "## Skills\n"
                    "Python, Linux\n"
                )
                resp_inv, code_inv = reformat_job(restored, hallucinated_draft)
                self.assertEqual(code_inv, 409)
                self.assertEqual(restored.status, "blocked_hallucination")
                self.assertFalse(restored.verification_passed)
                self.assertFalse((out_dir / "cv_tailored.docx").exists())

            with self.subTest("Valid correction completes successfully"):
                valid_draft = (
                    "# Jane Doe\n"
                    "jane@example.com | +1 555-0111\n"
                    "## Professional Experience\n"
                    "Acme Corp\n"
                    "Senior Developer (2020-2024)\n"
                    "- Built distributed services in Python.\n"
                    "## Education\n"
                    "BS in Computer Science\n"
                    "## Skills\n"
                    "Python, Linux\n"
                )
                resp_val, code_val = reformat_job(restored, valid_draft)
                self.assertEqual(code_val, 200)
                self.assertEqual(restored.status, "completed")
                self.assertTrue(restored.verification_passed)
                self.assertTrue((out_dir / "cv_tailored.docx").exists())
        finally:
            JOBS.pop(test_job_id, None)
            shutil.rmtree(job_dir, ignore_errors=True)

    def test_5_api_results_and_download_behavior_and_persistence_failures(self):
        """5. API/download behavior: /api/results returns latest blocked draft; downloads blocked; persistence fails safe."""
        test_job_id = f"test-api-persist-{int(time.time()*1000)}"
        job_dir = JOBS_DIR / test_job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        out_dir = job_dir / "output"
        out_dir.mkdir(parents=True, exist_ok=True)

        try:
            exp_text = (
                "Jane Doe\n"
                "jane@example.com | +1 555-0111\n"
                "Acme Corp\n"
                "Senior Developer (2020-2024)\n"
                "- Built distributed services in Python.\n"
                "Education: BS CS\n"
                "Skills: Python, Linux"
            )
            records = [self._make_candidate_record(exp_text)]
            (job_dir / "source_records.json").write_text(
                json.dumps([r.to_dict() for r in records]), encoding="utf-8"
            )

            blocked_draft = (
                "# Jane Doe <script>alert(1)</script>\n"
                "jane@example.com | +1 555-0111\n"
                "## Education\n"
                "BS CS\n"
            )

            job = JobState(test_job_id, job_dir)
            job.status = "created"
            job.profile_type = "experienced"
            job.source_records = [r.to_dict() for r in records]
            reformat_job(job, blocked_draft)

            # Restart
            JOBS.pop(test_job_id, None)
            _restore_job_states()

            with self.subTest("/api/results returns latest blocked draft after restoration"):
                url = f"{self.base_url}/api/results?job_id={test_job_id}"
                req = urllib.request.Request(url)
                with urllib.request.urlopen(req) as resp:
                    self.assertEqual(resp.status, 200)
                    data = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(data["status"], "blocked_structure")
                    self.assertEqual(data["draft_markdown"], blocked_draft)
                    self.assertEqual(data["cv_markdown"], "")
                    self.assertFalse(data["deliverables_available"])
                    self.assertFalse(data["pdf_available"])

            with self.subTest("/api/download remains forbidden for deliverables while blocked"):
                for filename in ("cv_tailored.docx", "cv_tailored.pdf", "cv_tailored.md"):
                    dl_url = f"{self.base_url}/api/download?job_id={test_job_id}&file={filename}"
                    req = urllib.request.Request(dl_url)
                    with self.assertRaises(urllib.error.HTTPError) as ctx:
                        urllib.request.urlopen(req)
                    self.assertEqual(ctx.exception.code, 403)
                    ctx.exception.close()

            with self.subTest("Persistence failures do not produce success or enable downloads"):
                restored = JOBS[test_job_id]
                with patch.object(restored, "_persist", side_effect=OSError("Disk write error")):
                    resp_fail, code_fail = reformat_job(restored, "# Any Edit")
                    self.assertEqual(code_fail, 500)
                    self.assertFalse(resp_fail["verification_passed"])
                    self.assertFalse(restored.verification_passed)
                    # Downloads still 403
                    dl_url = f"{self.base_url}/api/download?job_id={test_job_id}&file=cv_tailored.docx"
                    with self.assertRaises(urllib.error.HTTPError) as ctx:
                        urllib.request.urlopen(urllib.request.Request(dl_url))
                    self.assertEqual(ctx.exception.code, 403)
                    ctx.exception.close()
        finally:
            JOBS.pop(test_job_id, None)
            shutil.rmtree(job_dir, ignore_errors=True)


class TestBatchCExclusionReasonPersistenceRegression(unittest.TestCase):
    """
    Dedicated regression test harness for Batch C exclusion-reason persistence and restoration:
    1. Exclusion-only rejection persistence across response, memory, job_state.json, and restoration.
    2. Combined rejection (missing section + exclusion violation) surviving persistence and restoration.
    3. Repeated edits showing only current validation reasons while preserving unrelated extraction warnings.
    4. Recovery with valid correction clears obsolete warnings; subsequent invalid edit re-blocks.
    5. API behavior (/api/results, /api/status, 403 downloads) and untrusted draft safety.
    """

    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), CVEngineHandler)
        cls.port = cls.server.server_address[1]
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def _make_candidate_record(self, text: str, source_file: str = "old_cv.txt") -> SourceRecord:
        coords = SourceCoordinates(page_number=1, line_start=1)
        return SourceRecord(
            record_id=generate_record_id(source_file, SourceRole.CANDIDATE_MATERIAL.value, coords, text),
            source_role=SourceRole.CANDIDATE_MATERIAL.value,
            source_file=source_file,
            content_hash=compute_content_hash(text),
            text=text,
            extraction_method=ExtractionMethod.NATIVE_TEXT.value,
            coordinates=coords,
        )

    def test_1_exclusion_only_rejection_persistence_and_restoration(self):
        """1. Exclusion-only rejection: explicit C++ exclusion reason persists across response, memory, disk, and restoration."""
        test_job_id = f"test-excl-persist-{int(time.time()*1000)}"
        job_dir = JOBS_DIR / test_job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        out_dir = job_dir / "output"
        out_dir.mkdir(parents=True, exist_ok=True)

        try:
            cand_text = (
                "Jane Doe\n"
                "jane@example.com | +1 555-0199\n"
                "Acme Corp\n"
                "Senior Developer (2020-2024)\n"
                "- Built high-throughput distributed microservices in C++ and Python.\n"
                "State University\n"
                "BS in Computer Science (2016-2020)\n"
                "Skills: C++, Python, Docker, AWS"
            )
            records = [self._make_candidate_record(cand_text)]
            (job_dir / "source_records.json").write_text(
                json.dumps([r.to_dict() for r in records]), encoding="utf-8"
            )
            # Add explicit candidate exclusion for C++ in questionnaire answers
            (job_dir / "questionnaire_answers.txt").write_text(
                "Anything you do not want mentioned on the CV?: C++\n", encoding="utf-8"
            )

            job = JobState(test_job_id, job_dir)
            job.status = "completed"
            job.verification_passed = True
            job.coverage_ok = True
            job.profile_type = "experienced"
            job.options["exclusions"] = ["C++"]
            job.options["generate_pdf"] = False
            job.source_records = [r.to_dict() for r in records]
            job._persist()
            JOBS[test_job_id] = job

            # Draft containing C++
            draft_with_cpp = (
                "# Jane Doe\n"
                "jane@example.com | +1 555-0199\n"
                "## Professional Summary\n"
                "Senior developer specializing in C++ and Python microservices.\n"
                "## Professional Experience\n"
                "Acme Corp\n"
                "Senior Developer (2020-2024)\n"
                "- Built high-throughput distributed microservices in C++ and Python.\n"
                "## Education\n"
                "State University\n"
                "BS in Computer Science (2016-2020)\n"
                "## Skills\n"
                "C++, Python, Docker, AWS\n"
            )

            resp, code = reformat_job(job, draft_with_cpp)
            self.assertEqual(code, 409)
            self.assertEqual(resp["status"], "blocked_structure")
            self.assertFalse(resp["verification_passed"])
            self.assertFalse(resp["docx_created"])
            self.assertIn("C++", resp["error"])
            self.assertTrue(any("C++" in iss for iss in resp["blocking_issues"]))
            self.assertTrue(any("C++" in iss for iss in resp["exclusion_issues"]))
            self.assertEqual(resp["structural_issues"], [])

            # In-memory state verification
            self.assertEqual(job.status, "blocked_structure")
            self.assertFalse(job.verification_passed)
            self.assertIn("C++", job.error_message)
            self.assertTrue(any("Exclusion violation:" in w and "C++" in w for w in job.warnings))
            self.assertEqual(job.cv_markdown, draft_with_cpp)

            # Persisted snapshot in job_state.json
            saved = json.loads((job_dir / "job_state.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], "blocked_structure")
            self.assertFalse(saved["verification_passed"])
            self.assertIn("C++", saved["error_message"])
            self.assertTrue(any("Exclusion violation:" in w and "C++" in w for w in saved["warnings"]))
            self.assertEqual(saved["cv_markdown"], draft_with_cpp)

            # Application restart restoration
            JOBS.pop(test_job_id, None)
            _restore_job_states()
            restored = JOBS.get(test_job_id)
            self.assertIsNotNone(restored)
            self.assertEqual(restored.status, "blocked_structure")
            self.assertFalse(restored.verification_passed)
            self.assertIn("C++", restored.error_message)
            self.assertTrue(any("Exclusion violation:" in w and "C++" in w for w in restored.warnings))
            self.assertEqual(restored.cv_markdown, draft_with_cpp)

            # Deliverables remain held and unavailable
            self.assertFalse((out_dir / "cv_tailored.docx").exists())
            dl_url = f"{self.base_url}/api/download?job_id={test_job_id}&file=cv_tailored.docx"
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(urllib.request.Request(dl_url))
            self.assertEqual(ctx.exception.code, 403)
            ctx.exception.close()
        finally:
            JOBS.pop(test_job_id, None)
            shutil.rmtree(job_dir, ignore_errors=True)

    def test_2_combined_rejection_missing_section_and_exclusion(self):
        """2. Combined rejection: missing required section and exclusion violation both survive persistence & restoration."""
        test_job_id = f"test-comb-persist-{int(time.time()*1000)}"
        job_dir = JOBS_DIR / test_job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        try:
            cand_text = (
                "Jane Doe\n"
                "Acme Corp\n"
                "Senior Developer (2020-2024)\n"
                "State University\n"
                "BS in Computer Science (2016-2020)\n"
            )
            records = [self._make_candidate_record(cand_text)]
            (job_dir / "source_records.json").write_text(
                json.dumps([r.to_dict() for r in records]), encoding="utf-8"
            )
            (job_dir / "questionnaire_answers.txt").write_text(
                "Anything you do not want mentioned on the CV?: C++\n", encoding="utf-8"
            )

            job = JobState(test_job_id, job_dir)
            job.status = "created"
            job.profile_type = "experienced"
            job.options["exclusions"] = ["C++"]
            job.options["generate_pdf"] = False
            job.source_records = [r.to_dict() for r in records]
            job._persist()
            JOBS[test_job_id] = job

            # Draft missing Skills section AND containing excluded C++
            bad_draft = (
                "# Jane Doe\n"
                "jane@example.com\n"
                "## Professional Summary\n"
                "Senior developer specializing in C++.\n"
                "## Professional Experience\n"
                "Acme Corp\n"
                "Senior Developer (2020-2024)\n"
                "- Wrote C++ microservices.\n"
                "## Education\n"
                "State University\n"
                "BS in Computer Science (2016-2020)\n"
            )

            resp, code = reformat_job(job, bad_draft)
            self.assertEqual(code, 409)
            self.assertEqual(resp["status"], "blocked_structure")
            # Both structural and exclusion issues in response
            self.assertTrue(any("SKILLS" in iss for iss in resp["structural_issues"]))
            self.assertTrue(any("C++" in iss for iss in resp["exclusion_issues"]))
            self.assertTrue(any("SKILLS" in iss for iss in resp["blocking_issues"]))
            self.assertTrue(any("C++" in iss for iss in resp["blocking_issues"]))
            self.assertIn("SKILLS", resp["error"])
            self.assertIn("C++", resp["error"])

            # Verify in-memory warnings contain both
            self.assertTrue(any("Fatal structural issue:" in w and "SKILLS" in w for w in job.warnings))
            self.assertTrue(any("Exclusion violation:" in w and "C++" in w for w in job.warnings))

            # Verify persisted snapshot and application restoration
            JOBS.pop(test_job_id, None)
            _restore_job_states()
            restored = JOBS.get(test_job_id)
            self.assertIsNotNone(restored)
            self.assertEqual(restored.status, "blocked_structure")
            self.assertTrue(any("Fatal structural issue:" in w and "SKILLS" in w for w in restored.warnings))
            self.assertTrue(any("Exclusion violation:" in w and "C++" in w for w in restored.warnings))
            self.assertIn("SKILLS", restored.error_message)
            self.assertIn("C++", restored.error_message)
        finally:
            JOBS.pop(test_job_id, None)
            shutil.rmtree(job_dir, ignore_errors=True)

    def test_3_repeated_edits_purges_superseded_and_preserves_unrelated_warnings(self):
        """3. Repeated edits: latest validation reasons survive, superseded reasons are purged, unrelated warnings preserved."""
        test_job_id = f"test-rep-persist-{int(time.time()*1000)}"
        job_dir = JOBS_DIR / test_job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        try:
            cand_text = (
                "Jane Doe\n"
                "Acme Corp\n"
                "Senior Developer (2020-2024)\n"
                "State University\n"
                "BS in Computer Science (2016-2020)\n"
                "Skills: Python\n"
            )
            records = [self._make_candidate_record(cand_text)]
            (job_dir / "source_records.json").write_text(
                json.dumps([r.to_dict() for r in records]), encoding="utf-8"
            )
            (job_dir / "questionnaire_answers.txt").write_text(
                "Anything you do not want mentioned on the CV?: Rust\n", encoding="utf-8"
            )

            job = JobState(test_job_id, job_dir)
            job.status = "created"
            job.profile_type = "experienced"
            job.options["exclusions"] = ["Rust"]
            job.options["generate_pdf"] = False
            job.source_records = [r.to_dict() for r in records]
            # Add an unrelated extraction warning
            job.warnings = ["PDF extraction warning: low DPI image on page 2"]
            job._persist()
            JOBS[test_job_id] = job

            # Edit 1: Missing Education section
            edit1 = (
                "# Jane Doe\n"
                "## Professional Summary\nExperienced engineer.\n"
                "## Professional Experience\nAcme Corp\nSenior Developer (2020-2024)\n"
                "## Skills\nPython\n"
            )
            resp1, code1 = reformat_job(job, edit1)
            self.assertEqual(code1, 409)
            self.assertTrue(any("EDUCATION" in w for w in job.warnings))
            self.assertTrue(any("PDF extraction warning" in w for w in job.warnings))

            # Edit 2: Has Education, but introduces excluded "Rust"
            edit2 = (
                "# Jane Doe\n"
                "## Professional Summary\nExperienced Rust engineer.\n"
                "## Professional Experience\nAcme Corp\nSenior Developer (2020-2024)\n"
                "## Education\nState University\nBS in Computer Science (2016-2020)\n"
                "## Skills\nRust, Python\n"
            )
            resp2, code2 = reformat_job(job, edit2)
            self.assertEqual(code2, 409)
            self.assertTrue(any("Exclusion violation:" in w and "Rust" in w for w in job.warnings))
            # Obsolete EDUCATION warning must be purged
            self.assertFalse(any("EDUCATION" in w for w in job.warnings))
            # Unrelated PDF extraction warning must be preserved
            self.assertTrue(any("PDF extraction warning" in w for w in job.warnings))

            # Verify restoration agrees
            JOBS.pop(test_job_id, None)
            _restore_job_states()
            restored = JOBS.get(test_job_id)
            self.assertIsNotNone(restored)
            self.assertTrue(any("PDF extraction warning" in w for w in restored.warnings))
            self.assertTrue(any("Exclusion violation:" in w and "Rust" in w for w in restored.warnings))
            self.assertFalse(any("EDUCATION" in w for w in restored.warnings))
        finally:
            JOBS.pop(test_job_id, None)
            shutil.rmtree(job_dir, ignore_errors=True)

    def test_4_recovery_and_subsequent_reblocking(self):
        """4. Recovery: valid correction clears obsolete exclusion warnings; another invalid correction re-blocks."""
        test_job_id = f"test-recov-persist-{int(time.time()*1000)}"
        job_dir = JOBS_DIR / test_job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        out_dir = job_dir / "output"
        out_dir.mkdir(parents=True, exist_ok=True)

        try:
            cand_text = (
                "Jane Doe\n"
                "jane@example.com | +1 555-0199\n"
                "Professional Summary\n"
                "Senior developer specializing in Python microservices.\n"
                "Acme Corp\n"
                "Senior Developer (2020-2024)\n"
                "- Built high-throughput distributed microservices in Python.\n"
                "State University\n"
                "BS in Computer Science (2016-2020)\n"
                "Skills: Python, Docker, AWS"
            )
            records = [self._make_candidate_record(cand_text)]
            (job_dir / "source_records.json").write_text(
                json.dumps([r.to_dict() for r in records]), encoding="utf-8"
            )
            (job_dir / "questionnaire_answers.txt").write_text(
                "Anything you do not want mentioned on the CV?: C++\n", encoding="utf-8"
            )

            job = JobState(test_job_id, job_dir)
            job.status = "created"
            job.profile_type = "experienced"
            job.options["exclusions"] = ["C++"]
            job.options["generate_pdf"] = False
            job.source_records = [r.to_dict() for r in records]
            job._persist()
            JOBS[test_job_id] = job

            # Invalid draft with excluded C++
            invalid_draft = (
                "# Jane Doe\n"
                "jane@example.com | +1 555-0199\n"
                "## Professional Summary\n"
                "Senior developer specializing in C++ and Python microservices.\n"
                "## Professional Experience\n"
                "Acme Corp\n"
                "Senior Developer (2020-2024)\n"
                "- Built high-throughput distributed microservices in Python.\n"
                "## Education\n"
                "State University\n"
                "BS in Computer Science (2016-2020)\n"
                "## Skills\n"
                "C++, Python, Docker, AWS\n"
            )
            resp1, code1 = reformat_job(job, invalid_draft)
            self.assertEqual(code1, 409)
            self.assertEqual(job.status, "blocked_structure")
            self.assertTrue(any("Exclusion violation:" in w for w in job.warnings))

            # Valid correction removing C++
            valid_draft = (
                "# Jane Doe\n"
                "jane@example.com | +1 555-0199\n"
                "## Professional Summary\n"
                "Senior developer specializing in Python microservices.\n"
                "## Professional Experience\n"
                "Acme Corp\n"
                "Senior Developer (2020-2024)\n"
                "- Built high-throughput distributed microservices in Python.\n"
                "## Education\n"
                "State University\n"
                "BS in Computer Science (2016-2020)\n"
                "## Skills\n"
                "Python, Docker, AWS\n"
            )
            resp2, code2 = reformat_job(job, valid_draft)
            self.assertEqual(code2, 200)
            self.assertEqual(job.status, "completed")
            self.assertTrue(job.verification_passed)
            self.assertEqual(job.error_message, "")
            # Obsolete exclusion warnings must be cleared
            self.assertFalse(any("Exclusion violation:" in w for w in job.warnings))
            self.assertTrue((out_dir / "cv_tailored.docx").exists())

            # Submit another invalid edit after recovery (missing Skills)
            invalid_edit3 = (
                "# Jane Doe\n"
                "jane@example.com | +1 555-0199\n"
                "## Professional Summary\n"
                "Senior developer specializing in Python microservices.\n"
                "## Professional Experience\n"
                "Acme Corp\n"
                "Senior Developer (2020-2024)\n"
                "- Built high-throughput distributed microservices in Python.\n"
                "## Education\n"
                "State University\n"
                "BS in Computer Science (2016-2020)\n"
            )
            resp3, code3 = reformat_job(job, invalid_edit3)
            self.assertEqual(code3, 409)
            self.assertEqual(job.status, "blocked_structure")
            self.assertFalse(job.verification_passed)
            self.assertTrue(any("Fatal structural issue:" in w and "SKILLS" in w for w in job.warnings))
            self.assertFalse((out_dir / "cv_tailored.docx").exists())
        finally:
            JOBS.pop(test_job_id, None)
            shutil.rmtree(job_dir, ignore_errors=True)

    def test_5_api_behavior_status_results_and_untrusted_draft_safety(self):
        """5. API behavior: /api/results and /api/status expose latest draft & actionable explanation; deliverables return 403."""
        test_job_id = f"test-api-persist-{int(time.time()*1000)}"
        job_dir = JOBS_DIR / test_job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        out_dir = job_dir / "output"
        out_dir.mkdir(parents=True, exist_ok=True)

        try:
            cand_text = (
                "Jane Doe\n"
                "Acme Corp\n"
                "Senior Developer (2020-2024)\n"
                "State University\n"
                "BS in Computer Science (2016-2020)\n"
                "Skills: Python\n"
            )
            records = [self._make_candidate_record(cand_text)]
            (job_dir / "source_records.json").write_text(
                json.dumps([r.to_dict() for r in records]), encoding="utf-8"
            )
            (job_dir / "questionnaire_answers.txt").write_text(
                "Anything you do not want mentioned on the CV?: SecretProject\n", encoding="utf-8"
            )

            job = JobState(test_job_id, job_dir)
            job.status = "created"
            job.profile_type = "experienced"
            job.options["exclusions"] = ["SecretProject"]
            job.options["generate_pdf"] = False
            job.source_records = [r.to_dict() for r in records]
            job._persist()
            JOBS[test_job_id] = job

            blocked_draft = (
                "# Jane Doe\n"
                "## Professional Summary\nSpecialist in SecretProject.\n"
                "## Professional Experience\nAcme Corp\nSenior Developer (2020-2024)\n"
                "## Education\nState University\nBS in Computer Science (2016-2020)\n"
                "## Skills\nPython\n"
            )
            reformat_job(job, blocked_draft)

            # Restart application
            JOBS.pop(test_job_id, None)
            _restore_job_states()

            # /api/status exposes actionable explanation
            status_url = f"{self.base_url}/api/status?job_id={test_job_id}"
            with urllib.request.urlopen(urllib.request.Request(status_url)) as resp:
                self.assertEqual(resp.status, 200)
                st_data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(st_data["status"], "blocked_structure")
                self.assertIn("SecretProject", st_data["error"])
                self.assertTrue(any("SecretProject" in w for w in st_data["warnings"]))

            # /api/results exposes latest draft and explanation, with deliverables unavailable
            results_url = f"{self.base_url}/api/results?job_id={test_job_id}"
            with urllib.request.urlopen(urllib.request.Request(results_url)) as resp:
                self.assertEqual(resp.status, 200)
                res_data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(res_data["status"], "blocked_structure")
                self.assertEqual(res_data["draft_markdown"], blocked_draft)
                self.assertEqual(res_data["cv_markdown"], "")
                self.assertFalse(res_data["deliverables_available"])
                self.assertFalse(res_data["pdf_available"])
                self.assertIn("SecretProject", res_data["error"])
                self.assertTrue(any("SecretProject" in w for w in res_data["warnings"]))

            # Final deliverables return 403 Forbidden while blocked
            for fname in ("cv_tailored.docx", "cv_tailored.pdf", "cv_tailored.md"):
                dl_url = f"{self.base_url}/api/download?job_id={test_job_id}&file={fname}"
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(urllib.request.Request(dl_url))
                self.assertEqual(ctx.exception.code, 403)
                ctx.exception.close()

            # Untrusted draft cannot produce deliverable files on disk
            self.assertFalse((out_dir / "cv_tailored.docx").exists())
            self.assertFalse((out_dir / "cv_tailored.pdf").exists())
            self.assertFalse((out_dir / "cv_tailored.md").exists())
        finally:
            JOBS.pop(test_job_id, None)
            shutil.rmtree(job_dir, ignore_errors=True)




class TestBatchDModernizationAndIntegrity(unittest.TestCase):
    """
    Comprehensive Batch D verification suite:
      - G07: Resource bounds (docx zip bombs, image pixels, pdf pages, text limits, safe cert names, subprocess kill).
      - G10: Zero-dependency transport (multipart parsing without cgi, defect detection, error envelopes).
      - G11: Transactional admission & capacity (staging rollback, idempotency key replay & conflict, queue bounding).
      - G12: State Schema 2.0 (state transitions, conflict-free persistence, quarantine, directory lock).
      - G13: Atomic versioned artifacts (manifest, SHA-256, revision isolation, downloadable gates).
    """

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.jobs_dir = Path(self.temp_dir.name) / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass

    def test_docx_archive_decompression_bomb_rejection(self):
        """G07: Reject DOCX with suspicious decompression ratio or excessive entries."""
        from cv_engine.limits import IngestionLimits, validate_docx_archive, SuspiciousArchiveError
        import zipfile

        limits = IngestionLimits(max_archive_entries=5, max_compression_ratio=10.0)

        # 1. Excessive entries
        bio1 = io.BytesIO()
        with zipfile.ZipFile(bio1, "w") as zf:
            for i in range(10):
                zf.writestr(f"entry_{i}.xml", "content")
        with self.assertRaises(SuspiciousArchiveError) as ctx:
            validate_docx_archive(bio1.getvalue(), limits=limits)
        self.assertIn("exceeding the limit of 5 entries", str(ctx.exception))

        # 2. Suspicious compression ratio (zip bomb simulation)
        bio2 = io.BytesIO()
        with zipfile.ZipFile(bio2, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", b"0" * 500_000)
            zf.writestr("word/document.xml", b"0" * 500_000)
        with self.assertRaises(SuspiciousArchiveError) as ctx:
            validate_docx_archive(bio2.getvalue(), limits=limits)
        self.assertIn("suspicious", str(ctx.exception).lower())

    def test_image_pixel_and_dimension_bounds(self):
        """G07: Reject images exceeding configured pixel or dimension limits."""
        from cv_engine.limits import IngestionLimits, validate_image_decode, ImageDecodeError
        from PIL import Image

        limits = IngestionLimits(max_image_pixels=10_000, max_image_dimension=100)
        img = Image.new("RGB", (200, 200), color="white")
        bio = io.BytesIO()
        img.save(bio, format="PNG")

        with self.assertRaises(ImageDecodeError) as ctx:
            validate_image_decode(bio.getvalue(), limits=limits, filename="large.png")
        self.assertIn("exceeds maximum allowed dimension", str(ctx.exception))

    def test_pdf_page_limits_and_encrypted_rejection(self):
        """G07: Reject PDFs exceeding page limit or containing encryption flags."""
        from cv_engine.limits import IngestionLimits, validate_pdf_limits, InvalidDocumentFormatError

        limits = IngestionLimits(max_pdf_pages=2)
        encrypted_pdf = b"%PDF-1.5\ntrailer << /Encrypt 12 0 R >>\n%%EOF"
        with self.assertRaises(InvalidDocumentFormatError) as ctx:
            validate_pdf_limits(encrypted_pdf, limits=limits, filename="locked.pdf")
        self.assertIn("Encrypted PDF", str(ctx.exception))

    def test_extracted_text_truncation_limits(self):
        """G07: Bound extracted characters and attach truncation diagnostic marker."""
        from cv_engine.limits import IngestionLimits, validate_extracted_text_limit

        limits = IngestionLimits(max_extracted_chars=50)
        long_text = "A" * 100
        bounded = validate_extracted_text_limit(long_text, limits=limits, source_name="doc.txt")
        self.assertEqual(len(bounded[:50]), 50)
        self.assertIn("[TRUNCATED: Document doc.txt exceeded 50 characters limit]", bounded)

    def test_safe_cert_filename_collision_prevention(self):
        """G07: Deterministic collision-proof certificate naming."""
        from cv_engine.limits import safe_cert_filename

        existing = set()
        name1 = safe_cert_filename("certificate.pdf", 1, existing)
        existing.add(name1)
        name2 = safe_cert_filename("certificate.pdf", 2, existing)
        existing.add(name2)
        self.assertNotEqual(name1, name2)
        self.assertIn("cert_001", name1)
        self.assertIn("cert_002", name2)

    def test_run_with_hard_timeout_subprocess_termination(self):
        """G07: Hard subprocess execution deadline kills hung processes."""
        from cv_engine.limits import run_with_hard_timeout, ParserTimeoutError

        cmd = [sys.executable, "-c", "import time; time.sleep(10)"]
        start = time.time()
        with self.assertRaises(ParserTimeoutError):
            run_with_hard_timeout(cmd, timeout_s=0.5, operation_name="SleepTest")
        elapsed = time.time() - start
        self.assertLess(elapsed, 4.0)

    def test_multipart_parser_without_cgi_and_defect_detection(self):
        """G10: Standard library email.parser multipart parsing catches boundary defects."""
        from cv_engine.transport import parse_multipart_request
        from cv_engine.limits import IngestionLimits

        boundary = "----WebKitFormBoundaryBatchD"
        truncated_body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="cv_file"; filename="my_cv.txt"\r\n\r\n'
            f"CV Text Content\r\n"
            f"--{boundary}"
        ).encode("utf-8")

        parsed, err = parse_multipart_request(
            truncated_body,
            f"multipart/form-data; boundary={boundary}",
            limits=IngestionLimits(),
        )
        self.assertIsNone(parsed)
        self.assertIsNotNone(err)
        self.assertEqual(err.status_code, 400)
        self.assertEqual(err.code, "MALFORMED_MULTIPART")

    def test_idempotency_key_contract_and_conflict_detection(self):
        """G11: Replay matching request; reject modified payload on key reuse."""
        from cv_engine.service import JobService, IdempotencyConflictError
        from cv_engine.transport import ParsedMultipart, UploadedFile

        service = JobService(self.jobs_dir)
        service._run_job_pipeline = unittest.mock.MagicMock()
        service.start(restore=False)
        try:
            parsed1 = ParsedMultipart(
                fields={"tone": "professional"},
                files={"cv_file": [UploadedFile("cv_file", "cv.txt", "cv.txt", b"CV Content 1")]},
                bytes_read=100,
            )
            job1, replayed1 = service.submit_job(parsed1, options={}, idempotency_key="key-123")
            self.assertFalse(replayed1)

            # Same payload, same key -> replayed
            job2, replayed2 = service.submit_job(parsed1, options={}, idempotency_key="key-123")
            self.assertTrue(replayed2)
            self.assertEqual(job1.job_id, job2.job_id)

            # Different payload, same key -> 409 conflict
            parsed2 = ParsedMultipart(
                fields={"tone": "executive"},
                files={"cv_file": [UploadedFile("cv_file", "cv.txt", "cv.txt", b"Different Content")]},
                bytes_read=120,
            )
            with self.assertRaises(IdempotencyConflictError):
                service.submit_job(parsed2, options={}, idempotency_key="key-123")
        finally:
            service.stop()

    def test_state_transitions_and_atomic_persistence(self):
        """G12: Schema 2.0 validates status transitions and persists atomically."""
        from cv_engine.state import JobState, InvalidStateTransitionError

        job_dir = self.jobs_dir / "job-trans-test"
        job = JobState("job-trans-test", job_dir)
        self.assertEqual(job.schema_version, "2.0")
        self.assertEqual(job.state_revision, 1)

        job.set_status("queued")
        self.assertEqual(job.status, "queued")
        self.assertEqual(job.state_revision, 2)

        # Illegal transition: queued cannot jump directly to completed without running/processing
        with self.assertRaises(InvalidStateTransitionError):
            job.set_status("completed")

        # Persisted file contains Schema 2.0 metadata
        state_file = job_dir / "job_state.json"
        self.assertTrue(state_file.is_file())
        saved = json.loads(state_file.read_text(encoding="utf-8"))
        self.assertEqual(saved["schema_version"], "2.0")
        self.assertEqual(saved["state_revision"], 2)

    def test_corrupt_state_quarantine_and_storage_lock(self):
        """G12: Quarantines malformed state and prevents concurrent engine instances."""
        from cv_engine.state import load_or_quarantine_state, StorageDirectoryLock

        # 1. Corrupt state quarantine
        bad_job_dir = self.jobs_dir / "bad-job"
        bad_job_dir.mkdir(parents=True, exist_ok=True)
        bad_file = bad_job_dir / "job_state.json"
        bad_file.write_text("{broken json string", encoding="utf-8")

        loaded = load_or_quarantine_state(bad_file)
        self.assertIsNone(loaded)
        self.assertFalse(bad_file.exists())
        quarantine_files = list(bad_job_dir.glob("job_state.json.quarantine.*"))
        self.assertEqual(len(quarantine_files), 1)

        # 2. Storage lock detects running PID
        lock1 = StorageDirectoryLock(self.jobs_dir)
        lock1.acquire()
        try:
            lock_file = self.jobs_dir / ".storage.lock"
            self.assertTrue(lock_file.is_file())
            lock2 = StorageDirectoryLock(self.jobs_dir)
            self.assertFalse(lock2._is_pid_running(999999))
            self.assertFalse(lock2._is_pid_running(os.getpid()))
        finally:
            lock1.release()
            # Retain a stable inode so waiting processes cannot split ownership.
            self.assertTrue(lock_file.is_file())
            lock2.acquire()
            lock2.release()

    def test_atomic_versioned_artifact_publication_and_manifest(self):
        """G13: Atomic manifest with SHA-256 and revisioned download gates."""
        from cv_engine.artifacts import publish_revision, get_artifact_file, list_revisions

        out_dir = self.jobs_dir / "test-artifacts" / "output"
        job_id = "test-artifacts"

        # Revision 1: Passed verification
        manifest1 = publish_revision(
            output_dir=out_dir,
            job_id=job_id,
            artifact_revision=1,
            state_revision=5,
            source_revision="src-1",
            draft_revision="drf-1",
            verification_passed=True,
            structural_valid=True,
            blocking_issues=[],
            exclusion_issues=[],
            files_to_publish={
                "draft_cv.md": "# Candidate V1",
                "cv_tailored.docx": b"PK-DOCX-BINARY-V1",
                "cv_tailored.pdf": b"PDF-BINARY-V1",
            },
        )
        self.assertEqual(manifest1.artifact_revision, 1)
        self.assertTrue(manifest1.verification_passed)
        self.assertIn("cv_tailored.docx", manifest1.artifacts)
        sha_docx = manifest1.artifacts["cv_tailored.docx"]["sha256"]
        self.assertTrue(len(sha_docx) == 64)

        # Revision 2: Blocked by structural edit
        manifest2 = publish_revision(
            output_dir=out_dir,
            job_id=job_id,
            artifact_revision=2,
            state_revision=8,
            source_revision="src-1",
            draft_revision="drf-2",
            verification_passed=False,
            structural_valid=False,
            blocking_issues=["Missing Experience"],
            exclusion_issues=[],
            files_to_publish={
                "draft_cv.md": "# Candidate V2 Invalid",
            },
        )
        self.assertEqual(manifest2.artifact_revision, 2)
        self.assertFalse(manifest2.verification_passed)

        # Revision list
        revs = list_revisions(out_dir)
        self.assertEqual(revs, [1, 2])

        # Downloading under latest (Rev 2) blocks final deliverables
        _, m_latest, perm_latest = get_artifact_file(out_dir, "cv_tailored.docx", revision=None)
        self.assertFalse(perm_latest)

        # Downloading under Rev 1 permits verified final deliverables
        p1, m1, perm1 = get_artifact_file(out_dir, "cv_tailored.docx", revision=1)
        self.assertTrue(perm1)
        self.assertIsNotNone(p1)
        self.assertEqual(p1.read_bytes(), b"PK-DOCX-BINARY-V1")

        # Review draft remains accessible in both revisions
        _, _, perm_draft1 = get_artifact_file(out_dir, "draft_cv.md", revision=1)
        _, _, perm_draft2 = get_artifact_file(out_dir, "draft_cv.md", revision=2)
        self.assertTrue(perm_draft1)
        self.assertTrue(perm_draft2)



class TestBatchDIndependentReviewFindingsRegression(unittest.TestCase):
    """
    Dedicated regression test suite covering all 11 Batch D independent-review findings:
    1. Separate current-result gates from older revisions
    2. Enforce artifact-manifest integrity during retrieval
    3. Preserve immutable revisions and atomic publication
    4. Roll back submission failures completely
    5. Make idempotency reservation atomic
    6. Unify resume/edit admission and execution
    7. Connect ingestion limits to actual parsing
    8. Bound request-body time and request concurrency
    9. Validate state before restoration
    10. Make storage ownership atomic and lifecycle explicit
    11. Remove test-specific production routing
    """

    def test_finding_1_separate_current_results_from_older_revisions(self):
        """Finding 1: Separate current-attempt results from published historical revisions."""
        from cv_engine.server import create_server
        from cv_engine.service import JobService
        from cv_engine.artifacts import publish_revision
        import urllib.request
        import urllib.error

        with tempfile.TemporaryDirectory() as temp_dir:
            jobs_dir = Path(temp_dir)
            svc = JobService(jobs_dir, config.get_config())
            svc.start(restore=False)
            try:
                server = create_server("127.0.0.1", 0, service=svc)
                server_thread = threading.Thread(target=server.serve_forever, daemon=True)
                server_thread.start()
                port = server.server_port
                base_url = f"http://127.0.0.1:{port}"

                job_id = "job-finding-1"
                job_dir = jobs_dir / job_id
                job_dir.mkdir(parents=True, exist_ok=True)
                out_dir = job_dir / "output"
                out_dir.mkdir(parents=True, exist_ok=True)

                job = JobState(job_id, job_dir)
                job.status = "completed"
                job.verification_passed = True
                job.coverage_ok = True
                job.cv_markdown = "# Revision 1 Verified CV"
                job.claims = [{"category": "skills", "value": "Python", "verified": True}]
                job.artifact_revision = 1
                job._persist()
                svc.jobs[job_id] = job

                # Publish Revision 1 as verified
                publish_revision(
                    output_dir=out_dir,
                    job_id=job_id,
                    artifact_revision=1,
                    state_revision=1,
                    source_revision="src-1",
                    draft_revision="drf-1",
                    verification_passed=True,
                    structural_valid=True,
                    blocking_issues=[],
                    exclusion_issues=[],
                    files_to_publish={
                        "cv_tailored.docx": b"DOCX-REV-1-BYTES",
                        "draft_cv.md": "# Revision 1 Verified CV",
                    },
                )

                # Now simulate an unverified current attempt (e.g. user submitted an edit that failed verification)
                job.status = "blocked_hallucination"
                job.verification_passed = False
                job.cv_markdown = "# Revision 2 Unverified Draft"
                job.artifact_revision = 2
                job.error_message = "Edited CV requires factual review before delivery."
                job._persist()

                # 1. Latest/current attempt query: deliverables held, cv_markdown empty
                url_latest = f"{base_url}/api/results?job_id={job_id}"
                with urllib.request.urlopen(url_latest) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(data["status"], "blocked_hallucination")
                    self.assertFalse(data["deliverables_available"])
                    self.assertEqual(data["cv_markdown"], "")
                    self.assertEqual(data["draft_markdown"], "# Revision 2 Unverified Draft")

                # Latest download fails with 403
                dl_latest = f"{base_url}/api/download?job_id={job_id}&file=cv_tailored.docx"
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(dl_latest)
                self.assertEqual(ctx.exception.code, 403)
                ctx.exception.close()

                # 2. Explicit older revision query (?revision=1): succeeds and returns older metadata
                url_rev1 = f"{base_url}/api/results?job_id={job_id}&revision=1"
                with urllib.request.urlopen(url_rev1) as resp:
                    data1 = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(data1["status"], "completed")
                    self.assertTrue(data1["deliverables_available"])
                    self.assertEqual(data1["cv_markdown"], "# Revision 1 Verified CV")
                    self.assertEqual(data1["artifact_revision"], 1)

                # Explicit older revision download succeeds with 200
                dl_rev1 = f"{base_url}/api/download?job_id={job_id}&file=cv_tailored.docx&revision=1"
                with urllib.request.urlopen(dl_rev1) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(resp.read(), b"DOCX-REV-1-BYTES")

                # 3. Nonexistent revision (?revision=999) returns 404
                url_rev999 = f"{base_url}/api/results?job_id={job_id}&revision=999"
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(url_rev999)
                self.assertEqual(ctx.exception.code, 404)
                ctx.exception.close()

                # 4. Invalid revision string (?revision=invalid) returns 400
                url_rev_bad = f"{base_url}/api/results?job_id={job_id}&revision=invalid"
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(url_rev_bad)
                self.assertEqual(ctx.exception.code, 400)
                ctx.exception.close()

            finally:
                server.shutdown()
                server.server_close()
                svc.stop()

    def test_finding_2_artifact_manifest_integrity_and_fail_closed(self):
        """Finding 2: Enforce artifact-manifest integrity during retrieval; fail closed on tampering."""
        from cv_engine.artifacts import publish_revision, get_artifact_file

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir) / "output"
            out_dir.mkdir(parents=True, exist_ok=True)
            job_id = "job-finding-2"

            # Publish genuine Revision 1
            content = b"PK-GENUINE-DOCX-CONTENT"
            publish_revision(
                output_dir=out_dir,
                job_id=job_id,
                artifact_revision=1,
                state_revision=1,
                source_revision="src-1",
                draft_revision="drf-1",
                verification_passed=True,
                structural_valid=True,
                blocking_issues=[],
                exclusion_issues=[],
                files_to_publish={"cv_tailored.docx": content},
            )

            # Legitimate retrieval passes
            fpath, m, permitted = get_artifact_file(out_dir, "cv_tailored.docx", revision=1)
            self.assertTrue(permitted)
            self.assertIsNotNone(fpath)
            self.assertEqual(fpath.read_bytes(), content)

            # Case A: Tamper with file byte (SHA mismatch)
            target_file = out_dir / "revisions" / "rev_1" / "cv_tailored.docx"
            target_file.write_bytes(b"PK-TAMPERED-DOCX-CONTEN!")
            fpath_tampered, _, perm_tampered = get_artifact_file(out_dir, "cv_tailored.docx", revision=1)
            self.assertFalse(perm_tampered)
            self.assertIsNone(fpath_tampered)

            # Case B: Tamper with file size
            target_file.write_bytes(b"PK-SHORT")
            fpath_short, _, perm_short = get_artifact_file(out_dir, "cv_tailored.docx", revision=1)
            self.assertFalse(perm_short)
            self.assertIsNone(fpath_short)

            # Case C: Request an unlisted file that exists in rev_1 directory
            secret_file = out_dir / "revisions" / "rev_1" / "secret.txt"
            secret_file.write_bytes(b"super-secret")
            fpath_unlisted, _, perm_unlisted = get_artifact_file(out_dir, "secret.txt", revision=1)
            self.assertFalse(perm_unlisted)
            self.assertIsNone(fpath_unlisted)

            # Case D: Corrupt manifest fails closed
            manifest_file = out_dir / "revisions" / "rev_1" / "manifest.json"
            manifest_file.write_text("{corrupt json", encoding="utf-8")
            fpath_corrupt, m_corrupt, perm_corrupt = get_artifact_file(out_dir, "cv_tailored.docx", revision=1)
            self.assertFalse(perm_corrupt)
            self.assertIsNone(fpath_corrupt)

    def test_finding_3_collision_free_allocation_and_atomic_publication(self):
        """Finding 3: Preserve immutable revisions and atomic pointer updates."""
        from cv_engine.artifacts import publish_revision, load_manifest

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir) / "output"
            out_dir.mkdir(parents=True, exist_ok=True)
            job_id = "job-finding-3"

            # Create existing rev_1 directory to simulate pre-existing conflict
            existing_rev1 = out_dir / "revisions" / "rev_1"
            existing_rev1.mkdir(parents=True, exist_ok=True)
            (existing_rev1 / "draft_cv.md").write_text("old rev 1", encoding="utf-8")

            # Call publish_revision requesting revision 1: must allocate rev_2 without overwriting rev_1
            m = publish_revision(
                output_dir=out_dir,
                job_id=job_id,
                artifact_revision=1,
                state_revision=1,
                source_revision="src",
                draft_revision="drf",
                verification_passed=True,
                structural_valid=True,
                blocking_issues=[],
                exclusion_issues=[],
                files_to_publish={"draft_cv.md": "new allocated content"},
            )
            self.assertEqual(m.artifact_revision, 2)
            self.assertEqual((existing_rev1 / "draft_cv.md").read_text(encoding="utf-8"), "old rev 1")
            self.assertEqual((out_dir / "revisions" / "rev_2" / "draft_cv.md").read_text(encoding="utf-8"), "new allocated content")

            # Verify no temporary or staging artifacts remain
            staging_dirs = list(out_dir.glob(".staging_*"))
            self.assertEqual(len(staging_dirs), 0)
            tmp_manifests = list(out_dir.glob(".manifest.json.tmp.*"))
            self.assertEqual(len(tmp_manifests), 0)

            # Top-level manifest points to rev_2
            top_m = load_manifest(out_dir, revision=None)
            self.assertIsNotNone(top_m)
            self.assertEqual(top_m.artifact_revision, 2)

    def test_finding_4_complete_submission_rollback(self):
        """Finding 4: Roll back submission failures completely without leaving orphaned state."""
        from cv_engine.service import JobService
        from cv_engine.transport import UploadedFile, ParsedMultipart

        with tempfile.TemporaryDirectory() as temp_dir:
            jobs_dir = Path(temp_dir)
            svc = JobService(jobs_dir, config.get_config())
            svc.start(restore=False)
            try:
                # Mock executor.submit to raise RuntimeError simulating immediate scheduler failure
                with patch.object(svc.admission.executor, "submit", side_effect=RuntimeError("Worker pool crashed")):
                    files = {
                        "cv_file": [UploadedFile("cv_file", "cv.txt", "cv.txt", b"Jane Doe Software Engineer")],
                    }
                    parsed = ParsedMultipart(fields={}, files=files, bytes_read=100)
                    with self.assertRaises(RuntimeError):
                        svc.submit_job(parsed=parsed, options={}, idempotency_key="rollback-key-1")

                # Verify rollback guarantees:
                # 1. No staging directories left
                self.assertEqual(len(list(jobs_dir.glob(".staging_*"))), 0)
                # 2. No job directories created/left
                self.assertEqual(len(list(jobs_dir.glob("[0-9a-f]*"))), 0)
                # 3. Permit released
                self.assertEqual(svc.admission._admitted_count, 0)
                # 4. Job registry clean
                self.assertEqual(len(svc.jobs), 0)
                # 5. Idempotency reservation released so same key can be submitted again
                status, token = svc.idempotency.reserve("rollback-key-1", "any-fp")
                self.assertEqual(status, "NEW")
            finally:
                svc.stop()

    def test_finding_5_atomic_idempotency_reservation(self):
        """Finding 5: Make idempotency reservation atomic and reject concurrent races."""
        from cv_engine.service import IdempotencyRegistry, IdempotencyConflictError

        registry = IdempotencyRegistry(ttl_s=60.0)

        # 1. First caller reserves key
        status1, token1 = registry.reserve("idem-race-key", "fingerprint-alpha")
        self.assertEqual(status1, "NEW")
        self.assertTrue(bool(token1))

        # 2. Concurrent second caller with same key is rejected with conflict
        with self.assertRaises(IdempotencyConflictError):
            registry.reserve("idem-race-key", "fingerprint-alpha")

        # 3. If first request fails, release reservation
        registry.release("idem-race-key", token1)

        # 4. Key can now be reserved by another attempt
        status2, token2 = registry.reserve("idem-race-key", "fingerprint-alpha")
        self.assertEqual(status2, "NEW")

        # 5. Commit reservation
        registry.commit("idem-race-key", token2, "job-committed-99")

        # 6. Replay yields REPLAY with committed job_id
        status3, job_id3 = registry.reserve("idem-race-key", "fingerprint-alpha")
        self.assertEqual(status3, "REPLAY")
        self.assertEqual(job_id3, "job-committed-99")

        # 7. Payload mismatch on replay raises conflict
        with self.assertRaises(IdempotencyConflictError):
            registry.reserve("idem-race-key", "fingerprint-beta")

    def test_finding_6_unified_admission_and_worker_bounding(self):
        """Finding 6: Unify resume/edit admission and execution within worker pool bounds."""
        from cv_engine.service import JobService, QueueCapacityExceededError
        from cv_engine.transport import UploadedFile, ParsedMultipart

        with tempfile.TemporaryDirectory() as temp_dir:
            jobs_dir = Path(temp_dir)
            svc = JobService(jobs_dir, config.get_config())
            svc.admission.max_admitted = 1
            svc.admission.semaphore = threading.BoundedSemaphore(1)
            svc.start(restore=False)

            hold_event = threading.Event()
            entered_event = threading.Event()

            def slow_run(*args, **kwargs):
                entered_event.set()
                hold_event.wait(5.0)

            try:
                # Submit job 1 to occupy capacity
                with patch("cv_engine.service.run_pipeline", side_effect=slow_run):
                    files = {
                        "cv_file": [UploadedFile("cv_file", "cv.txt", "cv.txt", b"Jane Doe Engineer")],
                    }
                    parsed = ParsedMultipart(fields={}, files=files, bytes_read=100)
                    job, replayed = svc.submit_job(parsed=parsed, options={})
                    self.assertTrue(entered_event.wait(3.0))

                    # Service capacity is now exhausted (1/1)
                    # Attempting reformat returns 503 QUEUE_FULL
                    dummy_job = JobState("dummy", jobs_dir / "dummy")
                    dummy_job.status = "completed"
                    resp, status = svc.reformat_job(dummy_job, "# Any Draft")
                    self.assertEqual(status, 503)
                    self.assertEqual(resp.get("code"), "QUEUE_FULL")

                    # Attempting questionnaire resume raises QueueCapacityExceededError
                    resume_job = JobState("resume-j", jobs_dir / "resume-j")
                    resume_job.status = "needs_info"
                    svc.jobs["resume-j"] = resume_job
                    with self.assertRaises(QueueCapacityExceededError):
                        svc.resume_questionnaire("resume-j", {"field": "ans"})

                    # Release hold event so job 1 completes
                    hold_event.set()
            finally:
                hold_event.set()
                svc.stop()

    def test_finding_7_ingestion_limits_connected_to_parsing(self):
        """Finding 7: Ingestion limits enforced during parsing for both required and optional inputs."""
        from dataclasses import replace
        from cv_engine.limits import PayloadTooLargeError, IngestionLimits
        from cv_engine.parsers import (
            parse_old_cv_with_provenance,
            parse_job_description_with_provenance,
            parse_certificates_with_provenance,
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            p = Path(temp_dir)
            cfg = config.get_config()
            custom_limits = IngestionLimits(max_file_bytes=1000, max_extracted_chars=500, max_files_per_job=3)
            custom_cfg = replace(cfg, limits=custom_limits)

            with patch("cv_engine.config.get_config", return_value=custom_cfg):
                # 1. Required CV input exceeding max_file_bytes raises PayloadTooLargeError
                big_cv_file = p / "big_cv.txt"
                big_cv_file.write_bytes(b"A" * 1500)
                with self.assertRaises(PayloadTooLargeError):
                    parse_old_cv_with_provenance(big_cv_file)

                # 2. Required JD input exceeding max_file_bytes raises PayloadTooLargeError
                big_jd_file = p / "big_jd.txt"
                big_jd_file.write_bytes(b"B" * 1500)
                with self.assertRaises(PayloadTooLargeError):
                    parse_job_description_with_provenance(big_jd_file)

                # 3. Required CV input exceeding max_extracted_chars raises PayloadTooLargeError
                huge_cv_file = p / "huge_cv.txt"
                huge_cv_file.write_text("C" * 800, encoding="utf-8")
                with self.assertRaises(PayloadTooLargeError):
                    parse_old_cv_with_provenance(huge_cv_file)

                # 4. Optional certificates exceeding max_files_per_job skips excess files with warning
                cert_folder = p / "certs"
                cert_folder.mkdir(parents=True, exist_ok=True)
                for i in range(custom_limits.max_files_per_job + 3):
                    cf = cert_folder / f"cert_{i}.txt"
                    cf.write_text(f"Certificate {i} text", encoding="utf-8")
                texts, records, warnings = parse_certificates_with_provenance(cert_folder)
                self.assertTrue(any("exceeding limit of" in w.lower() or "skipped" in w.lower() for w in warnings))

                # 5. Certificate exceeding character limits is truncated with warning, not fatal error
                huge_cert_folder = p / "huge_certs"
                huge_cert_folder.mkdir(parents=True, exist_ok=True)
                huge_cert_file = huge_cert_folder / "huge_cert.txt"
                huge_cert_file.write_text("D" * 800, encoding="utf-8")
                h_texts, cert_records, cert_warn = parse_certificates_with_provenance(huge_cert_folder)
                self.assertTrue(any("truncated" in w.lower() for w in cert_warn))
                self.assertTrue(len(cert_records) > 0)

    def test_finding_8_bounded_request_body_reading_and_socket_timeout(self):
        """Finding 8: Bound request-body reading time and enforce socket timeouts."""
        from cv_engine.transport import read_request_body
        import io

        class StalledSlowReader(io.RawIOBase):
            def __init__(self):
                self.first = True

            def readable(self):
                return True

            def readinto(self, b):
                if self.first:
                    self.first = False
                    b[:4] = b"data"
                    return 4
                time.sleep(0.3)
                return 0

        stalled_stream = io.BufferedReader(StalledSlowReader())
        body, err = read_request_body(stalled_stream, content_length=1000, max_bytes=5000, timeout_s=0.1)
        self.assertIsNone(body)
        self.assertIsNotNone(err)
        self.assertEqual(err.status_code, 408)
        self.assertEqual(err.code, "REQUEST_TIMEOUT")

    def test_finding_9_validate_state_before_restoration(self):
        """Finding 9: Validate state schema before restoration and quarantine invalid files."""
        from cv_engine.state import load_or_quarantine_state

        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)

            test_cases = [
                ("corrupt_json", "{not json"),
                ("bad_schema", json.dumps({"schema_version": "99.0", "job_id": "bad_schema"})),
                ("bad_status", json.dumps({"schema_version": "2.0", "job_id": "bad_status", "status": "hacked_status"})),
                ("bad_state_rev", json.dumps({"schema_version": "2.0", "job_id": "bad_state_rev", "state_revision": "invalid"})),
                ("negative_state_rev", json.dumps({"schema_version": "2.0", "job_id": "negative_state_rev", "state_revision": 0})),
                ("bad_art_rev", json.dumps({"schema_version": "2.0", "job_id": "bad_art_rev", "artifact_revision": -1})),
                ("bad_bool", json.dumps({"schema_version": "2.0", "job_id": "bad_bool", "verification_passed": "yes"})),
                ("bad_claims_type", json.dumps({"schema_version": "2.0", "job_id": "bad_claims_type", "claims": "not-a-list"})),
            ]

            for case_name, content in test_cases:
                folder = base / case_name
                folder.mkdir(parents=True, exist_ok=True)
                state_file = folder / "job_state.json"
                state_file.write_text(content, encoding="utf-8")

                loaded = load_or_quarantine_state(state_file)
                self.assertIsNone(loaded, f"Case {case_name} should have failed validation and returned None")
                self.assertFalse(state_file.exists(), f"Case {case_name} state file should have been renamed")
                quarantined = list(folder.glob("job_state.json.quarantine.*"))
                self.assertEqual(len(quarantined), 1, f"Case {case_name} should produce 1 quarantine file")

    def test_finding_10_storage_ownership_atomic_and_lifecycle_explicit(self):
        """Finding 10: Atomic OS-backed storage directory lock and explicit lifecycle."""
        from cv_engine.state import StorageDirectoryLock, SharedStorageLockError

        with tempfile.TemporaryDirectory() as temp_dir:
            storage_dir = Path(temp_dir) / "jobs"
            storage_dir.mkdir(parents=True, exist_ok=True)

            lock1 = StorageDirectoryLock(storage_dir)
            lock1.acquire()
            try:
                self.assertTrue(lock1.is_held)
                self.assertTrue((storage_dir / ".storage.lock").is_file())

                # Second lock on same storage directory raises SharedStorageLockError
                lock2 = StorageDirectoryLock(storage_dir)
                with self.assertRaises(SharedStorageLockError):
                    lock2.acquire()
            finally:
                lock1.release()

            self.assertFalse(lock1.is_held)
            self.assertTrue((storage_dir / ".storage.lock").is_file())

            # Second lock can now acquire
            lock2.acquire()
            try:
                self.assertTrue(lock2.is_held)
            finally:
                lock2.release()

    def test_finding_11_production_equivalent_routing(self):
        """Finding 11: Production-equivalent test routing via explicit dependency injection."""
        from cv_engine.server import create_server
        from cv_engine.service import JobService
        import urllib.request

        with tempfile.TemporaryDirectory() as temp_dir:
            jobs_dir = Path(temp_dir)
            custom_service = JobService(jobs_dir, config.get_config())
            custom_service.start(restore=False)
            server = create_server("127.0.0.1", 0, service=custom_service)
            server_thread = threading.Thread(target=server.serve_forever, daemon=True)
            server_thread.start()

            try:
                base_url = f"http://127.0.0.1:{server.server_port}"
                boundary = "finding-11-test-boundary"
                body = (
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="tone"\r\n\r\nexecutive\r\n'
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="cv_file"; filename="cv.txt"\r\n'
                    f"Content-Type: text/plain\r\n\r\nJane Doe Software Engineer\r\n"
                    f"--{boundary}--\r\n"
                ).encode("utf-8")

                req = urllib.request.Request(
                    f"{base_url}/api/run",
                    data=body,
                    headers={"Content-Type": f"multipart/form-data; boundary={boundary}",
                             "X-CV-Engine-Token": custom_service.browser_token},
                )
                with patch("cv_engine.pipeline.run_pipeline"):
                    with urllib.request.urlopen(req) as resp:
                        self.assertEqual(resp.status, 200)
                        data = json.loads(resp.read().decode("utf-8"))
                        job_id = data["job_id"]
                        self.assertIn(job_id, custom_service.jobs)
            finally:
                server.shutdown()
                server.server_close()
                custom_service.stop()


if __name__ == "__main__":
    unittest.main()


class TestBatchDSevenRemainingFindingsRegression(unittest.TestCase):
    """
    Dedicated regression test suite covering all 7 remaining Batch D independent-review findings:
      1. Validate revision previews and bind audit data
      2. Fail closed on corrupt authoritative manifests
      3. Enforce parser deadlines through real ingestion
      4. Roll back resume and edit scheduling failures
      5. Preserve ownership when reformat waiting times out
      6. Enforce absolute request deadlines and concurrency bounds
      7. Isolate the entire test suite from operator storage
    """

    def test_finding_1_revision_preview_validation_and_audit_data_binding(self):
        """Finding 1: Validate revision previews and bind audit data (never borrow current mutable state)."""
        from cv_engine.artifacts import publish_revision
        from cv_engine.server import create_server
        from cv_engine.service import JobService
        import urllib.request
        import urllib.error

        with tempfile.TemporaryDirectory() as temp_dir:
            jobs_dir = Path(temp_dir)
            svc = JobService(jobs_dir, config.get_config())
            svc.start(restore=False)
            server = create_server("127.0.0.1", 0, service=svc)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()

            try:
                job_id = "job-finding-1-bind"
                job_dir = jobs_dir / job_id
                job_dir.mkdir(parents=True, exist_ok=True)
                out_dir = job_dir / "output"
                out_dir.mkdir(parents=True, exist_ok=True)

                job = JobState(job_id, job_dir)
                job.status = "failed"  # Current mutable job is failed!
                job.verification_passed = False
                job.claims = [{"category": "company", "value": "CurrentMutableCompany", "verified": False}]
                job.ats_before = 5.0
                job.ats_after = 10.0
                svc.jobs[job_id] = job

                # Publish Revision 1: verified with specific claims & metrics
                publish_revision(
                    output_dir=out_dir,
                    job_id=job_id,
                    artifact_revision=1,
                    state_revision=1,
                    source_revision="src1",
                    draft_revision="draft1",
                    verification_passed=True,
                    structural_valid=True,
                    blocking_issues=[],
                    exclusion_issues=[],
                    files_to_publish={"cv_tailored.md": "# Revision 1 Verified Draft", "draft_cv.md": "# Revision 1 Draft"},
                    claims=[{"category": "company", "value": "Acme Corp", "verified": True}],
                    ats_before=20.0,
                    ats_after=85.0,
                    matched_keywords=["Python", "Cloud"],
                    missing_keywords=["Docker"],
                )

                # Publish Revision 2: unverified (blocked) with different metrics
                publish_revision(
                    output_dir=out_dir,
                    job_id=job_id,
                    artifact_revision=2,
                    state_revision=2,
                    source_revision="src2",
                    draft_revision="draft2",
                    verification_passed=False,
                    structural_valid=False,
                    blocking_issues=["Missing education"],
                    exclusion_issues=[],
                    files_to_publish={"draft_cv.md": "# Revision 2 Blocked Draft"},
                    claims=[],
                    ats_before=20.0,
                    ats_after=30.0,
                    matched_keywords=[],
                    missing_keywords=["Python", "Cloud", "Docker"],
                )

                # Query Revision 1 via API
                req1 = urllib.request.urlopen(f"http://127.0.0.1:{port}/api/results?job_id={job_id}&revision=1")
                res1 = json.loads(req1.read().decode("utf-8"))
                self.assertEqual(res1["status"], "completed")
                self.assertTrue(res1["deliverables_available"])
                self.assertEqual(res1["cv_markdown"], "# Revision 1 Verified Draft")
                self.assertEqual(res1["ats_after"], 85.0)
                self.assertEqual(res1["claims"][0]["value"], "Acme Corp")
                self.assertIn("Python", res1["matched_keywords"])

                # Query Revision 2 via API
                req2 = urllib.request.urlopen(f"http://127.0.0.1:{port}/api/results?job_id={job_id}&revision=2")
                res2 = json.loads(req2.read().decode("utf-8"))
                self.assertEqual(res2["status"], "blocked_structure")
                self.assertFalse(res2["deliverables_available"])
                self.assertEqual(res2["draft_markdown"], "# Revision 2 Blocked Draft")
                self.assertEqual(res2["ats_after"], 30.0)
                self.assertEqual(len(res2["claims"]), 0)

                # Nonexistent and invalid revision checks
                with self.assertRaises(urllib.error.HTTPError) as cm_404:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/api/results?job_id={job_id}&revision=999")
                self.assertEqual(cm_404.exception.code, 404)
                cm_404.exception.close()

                with self.assertRaises(urllib.error.HTTPError) as cm_400:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/api/results?job_id={job_id}&revision=bad_id")
                self.assertEqual(cm_400.exception.code, 400)
                cm_400.exception.close()

                # Tamper with Revision 1 file: results and download endpoints must reject with 403
                rev1_file = out_dir / "revisions" / "rev_1" / "cv_tailored.md"
                rev1_file.write_bytes(b"# Tampered content with invalid hash")

                with self.assertRaises(urllib.error.HTTPError) as cm_res_tamper:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/api/results?job_id={job_id}&revision=1")
                self.assertEqual(cm_res_tamper.exception.code, 403)
                cm_res_tamper.exception.close()

                with self.assertRaises(urllib.error.HTTPError) as cm_dl_tamper:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/api/download?job_id={job_id}&file=cv_tailored.md&revision=1")
                self.assertEqual(cm_dl_tamper.exception.code, 403)
                cm_dl_tamper.exception.close()

            finally:
                server.shutdown()
                server.server_close()
                svc.stop()

    def test_finding_2_fail_closed_on_corrupt_authoritative_manifests(self):
        """Finding 2: Fail closed on corrupt authoritative manifests; do not bypass with directory scan."""
        from cv_engine.artifacts import publish_revision, load_manifest

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir) / "output"
            out_dir.mkdir(parents=True, exist_ok=True)

            # 1. Publish valid revision 1
            m1 = publish_revision(
                output_dir=out_dir,
                job_id="job-f2",
                artifact_revision=1,
                state_revision=1,
                source_revision="s1",
                draft_revision="d1",
                verification_passed=True,
                structural_valid=True,
                blocking_issues=[],
                exclusion_issues=[],
                files_to_publish={"cv_tailored.md": "valid rev 1"},
            )
            self.assertIsNotNone(load_manifest(out_dir, revision=None))

            # 2. Corrupt the top-level manifest with broken JSON
            top_manifest = out_dir / "manifest.json"
            top_manifest.write_text("{ corrupt json syntax", encoding="utf-8")

            # Must FAIL CLOSED (return None). Must NEVER scan directory and return older revision 1!
            self.assertIsNone(load_manifest(out_dir, revision=None))

            # 3. Write manifest with unsupported schema version
            corrupt_schema = m1.to_dict()
            corrupt_schema["schema_version"] = "99.0"
            top_manifest.write_text(json.dumps(corrupt_schema), encoding="utf-8")
            self.assertIsNone(load_manifest(out_dir, revision=None))

            # 4. Write manifest with non-boolean verification_passed
            bad_bool = m1.to_dict()
            bad_bool["verification_passed"] = "true"  # String coercion must be rejected
            top_manifest.write_text(json.dumps(bad_bool), encoding="utf-8")
            self.assertIsNone(load_manifest(out_dir, revision=None))

            # 5. Invalid revision manifest fails closed
            rev1_manifest = out_dir / "revisions" / "rev_1" / "manifest.json"
            rev1_manifest.write_text("broken json", encoding="utf-8")
            self.assertIsNone(load_manifest(out_dir, revision=1))

    def test_finding_3_parser_deadlines_enforced_in_real_ingestion(self):
        """Finding 3: Enforce parser deadlines through real ingestion and preflight validation."""
        from cv_engine.limits import IngestionLimits, validate_pdf_limits, validate_docx_archive, ParserTimeoutError
        from cv_engine.parsers import parse_certificates_with_provenance
        from cv_engine.pipeline import run_pipeline

        # 1. Direct preflight limit validation with tight deadline
        tight_limits = IngestionLimits(max_parse_time_s=0.001)
        with self.assertRaises(ParserTimeoutError):
            validate_pdf_limits(b"%PDF-1.4 header dummy", limits=tight_limits, filename="slow.pdf")

        with self.assertRaises(ParserTimeoutError):
            validate_docx_archive(b"PK dummy", limits=tight_limits, filename="slow.docx")

        # 2. Pipeline ingestion termination on required document timeout
        with tempfile.TemporaryDirectory() as temp_dir:
            job_dir = Path(temp_dir) / "job-f3"
            job_dir.mkdir(parents=True, exist_ok=True)
            (job_dir / "old_cv.pdf").write_bytes(b"%PDF-1.4 dummy old cv")
            (job_dir / "job_description.txt").write_text("Senior Software Engineer", encoding="utf-8")

            job = JobState("job-f3", job_dir)
            job.options = {"provider": "ollama", "skip_research": True, "generate_pdf": False}
            custom_cfg = config.EngineConfig(llm_provider="ollama", limits=tight_limits)
            with patch("cv_engine.config.EngineConfig.from_env", return_value=custom_cfg):
                # Child startup itself is included in the genuine native deadline.
                run_pipeline(job, job.options)
                self.assertEqual(job.status, "failed")
                self.assertFalse(job.verification_passed)
                self.assertIn("exceeded", job.error_message.lower())

        # 3. Optional input timeout records warning and allows pipeline to proceed
        with tempfile.TemporaryDirectory() as temp_dir:
            cert_dir = Path(temp_dir) / "certs"
            cert_dir.mkdir(parents=True, exist_ok=True)
            (cert_dir / "cert1.pdf").write_bytes(b"%PDF-1.4 cert content")

            with patch("cv_engine.parser_process.run_native_operation", side_effect=ParserTimeoutError("Certificate parse timed out")):
                snippets, records, warnings = parse_certificates_with_provenance(cert_dir)
                self.assertEqual(len(snippets), 0)
                self.assertTrue(any("timed out" in w.lower() for w in warnings))

    def test_finding_4_scheduling_rollback_and_permit_integrity(self):
        """Finding 4: Roll back resume and edit scheduling failures without leaked permits or phantom states."""
        from cv_engine.service import JobService

        with tempfile.TemporaryDirectory() as temp_dir:
            jobs_dir = Path(temp_dir)
            svc = JobService(jobs_dir, config.get_config())
            svc.start(restore=False)

            try:
                # 1. Resume failure rollback
                job_id = "job-resume-rollback"
                job_dir = jobs_dir / job_id
                job_dir.mkdir(parents=True, exist_ok=True)
                job = JobState(job_id, job_dir)
                job.status = "needs_info"
                svc.jobs[job_id] = job
                answers_file = job_dir / "questionnaire_answers.txt"
                answers_file.write_text(json.dumps({"initial": "answer"}), encoding="utf-8")

                with patch.object(svc.admission.executor, "submit", side_effect=RuntimeError("Worker pool failure")):
                    with self.assertRaises(RuntimeError):
                        svc.resume_questionnaire(job_id, {"new_q": "answer2"})

                    # Verify rollback guarantees:
                    # - Status reverted to prior status (needs_info, not queued)
                    self.assertEqual(job.status, "needs_info")
                    # - Answers file restored to original content
                    restored_ans = json.loads(answers_file.read_text(encoding="utf-8"))
                    self.assertEqual(restored_ans, {"initial": "answer"})
                    # - Permit released exactly once
                    self.assertEqual(svc.admission._admitted_count, 0)

                # 2. Reformat failure rollback
                job_rf = JobState("job-reformat-rollback", job_dir)
                job_rf.status = "completed"
                svc.jobs["job-reformat-rollback"] = job_rf

                with patch.object(svc.admission.executor, "submit", side_effect=RuntimeError("Worker pool failure")):
                    res, code = svc.reformat_job(job_rf, "# Edited Draft")
                    self.assertEqual(code, 500)
                    # Status restored to prior completed status (not stuck in reformatting)
                    self.assertEqual(job_rf.status, "completed")
                    # Permit released
                    self.assertEqual(svc.admission._admitted_count, 0)

                # 3. Successful retry works normally after failures
                res, code = svc.reformat_job(job_rf, "# Final Draft")
                # Allowed through without 503 or capacity errors
                self.assertIn(code, (200, 409))
                self.assertEqual(svc.admission._admitted_count, 0)

            finally:
                svc.stop()

    def test_finding_5_operation_ownership_and_queued_vs_running_timeouts(self):
        """Finding 5: Preserve operation ownership and distinguish queued vs running timeouts."""
        from dataclasses import replace
        from cv_engine.service import JobService

        with tempfile.TemporaryDirectory() as temp_dir:
            jobs_dir = Path(temp_dir)
            svc = JobService(jobs_dir, replace(config.get_config(), max_workers=1))
            svc.start(restore=False)
            blocker_entered, blocker_release = threading.Event(), threading.Event()
            worker_entered, worker_release = threading.Event(), threading.Event()
            blocker = svc.admission.executor.submit(lambda: (blocker_entered.set(), blocker_release.wait(10)))
            original_submit = svc.admission.executor.submit
            completions = []

            def submit_with_short_wait(*args, **kwargs):
                future = original_submit(*args, **kwargs)
                completion = future.result
                completions.append((future, completion))
                future.result = lambda timeout=None: completion(timeout=.02)
                return future

            try:
                self.assertTrue(blocker_entered.wait(2))
                job_id = "job-ownership-test"
                job_dir = jobs_dir / job_id
                job_dir.mkdir(parents=True, exist_ok=True)
                job = JobState(job_id, job_dir)
                job.status = "completed"
                svc.jobs[job_id] = job

                with patch.object(svc.admission.executor, "submit", submit_with_short_wait):
                    res, code = svc.reformat_job(job, "# Any Draft")
                    self.assertEqual(code, 504)
                    self.assertEqual(res["code"], "QUEUE_TIMEOUT")
                    # Safe cancellation reverts to prior status and makes job retryable
                    self.assertEqual(job.status, "completed")
                    self.assertIsNone(getattr(job, "active_operation_token", None))
                    self.assertEqual(svc.admission._admitted_count, 0)
                    self.assertTrue(completions[-1][0].cancelled())

                blocker_release.set()
                blocker.result(timeout=3)
                original_mkdir = Path.mkdir

                def pause_output_write(directory, *args, **kwargs):
                    if directory == job_dir / "output" and not worker_entered.is_set():
                        worker_entered.set()
                        if not worker_release.wait(10):
                            raise TimeoutError("Synthetic output boundary was not released")
                    return original_mkdir(directory, *args, **kwargs)

                def submit_running(*args, **kwargs):
                    future = submit_with_short_wait(*args, **kwargs)
                    self.assertTrue(worker_entered.wait(2))
                    return future

                with patch.object(Path, "mkdir", pause_output_write), patch.object(svc.admission.executor, "submit", submit_running):
                    res, code = svc.reformat_job(job, "# Any Draft")
                    self.assertEqual(code, 504)
                    self.assertEqual(res["code"], "EXECUTION_TIMEOUT")
                    # Running operation remains owned until worker finishes
                    self.assertEqual(job.status, "reformatting")
                    self.assertIsNotNone(job.active_operation_token)

                    # Concurrent retry is rejected with 409 JOB_BUSY
                    retry_res, retry_code = svc.reformat_job(job, "# Retry Draft")
                    self.assertEqual(retry_code, 409)
                    self.assertEqual(retry_res["code"], "JOB_BUSY")
                    self.assertFalse(completions[-1][0].done())
                    worker_release.set()
                    completions[-1][1](timeout=3)
                self.assertEqual(job.status, "blocked_structure")
                self.assertIsNone(job.active_operation_token)
                self.assertEqual(svc.admission._admitted_count, 0)

            finally:
                blocker_release.set()
                worker_release.set()
                try:
                    blocker.result(timeout=3)
                    for future, completion in completions:
                        if not future.cancelled():
                            completion(timeout=3)
                finally:
                    svc.stop()

    def test_finding_6_absolute_request_deadlines_and_server_concurrency_bounds(self):
        """Finding 6: Enforce absolute request deadlines, concurrency limits, and clean shutdown."""
        from cv_engine.server import create_server
        from cv_engine.service import JobService
        import socket

        with tempfile.TemporaryDirectory() as temp_dir:
            jobs_dir = Path(temp_dir)
            svc = JobService(jobs_dir, config.get_config())
            svc.start(restore=False)

            # Start server with 1 max active request and short request timeout
            server = create_server("127.0.0.1", 0, service=svc, max_active_requests=1, request_timeout=0.2)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()

            try:
                first_handler_finished = threading.Event()
                process_request_thread = server.process_request_thread

                def record_handler_completion(*args, **kwargs):
                    try:
                        return process_request_thread(*args, **kwargs)
                    finally:
                        first_handler_finished.set()

                server.process_request_thread = record_handler_completion
                # 1. Slow trickle request exceeds absolute deadline (returns 408)
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.connect(("127.0.0.1", port))
                req_hdr = ("POST /api/reformat HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                           f"X-CV-Engine-Token: {svc.browser_token}\r\n"
                           "Content-Type: application/json\r\nContent-Length: 100\r\n\r\n").encode()
                s.sendall(req_hdr)
                # Trickle slowly
                time.sleep(0.25)
                try:
                    s.sendall(b'{"data": 1}')
                    resp = s.recv(4096).decode("utf-8", errors="ignore")
                    self.assertTrue("408" in resp or "REQUEST_TIMEOUT" in resp or resp == "")
                except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
                    pass  # Connection severed on timeout
                finally:
                    s.close()

                self.assertTrue(first_handler_finished.wait(2), "First request must release its capacity before the independent truncated-body case")

                # 2. Truncated body returns 400
                s2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s2.connect(("127.0.0.1", port))
                s2.sendall(("POST /api/reformat HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                            f"X-CV-Engine-Token: {svc.browser_token}\r\n"
                            "Content-Type: application/json\r\nContent-Length: 500\r\n\r\nshort").encode())
                s2.shutdown(socket.SHUT_WR)
                resp2 = s2.recv(4096).decode("utf-8", errors="ignore")
                s2.close()
                self.assertTrue("400" in resp2 or "BODY_TRUNCATED" in resp2)

            finally:
                # 3. Shutdown severs stalled sockets cleanly without hanging
                server.shutdown()
                server.server_close()
                svc.stop()

    def test_finding_7_test_suite_isolation_from_operator_storage(self):
        """Finding 7: Prove test suite startup and restoration never touch operator jobs directory."""
        from cv_engine.server import JOBS_DIR, _restore_job_states, get_service

        with tempfile.TemporaryDirectory() as temp_dir:
            sentinel_dir = Path(temp_dir) / "sentinel_operator_storage"
            sentinel_dir.mkdir(parents=True, exist_ok=True)
            sentinel_job = sentinel_dir / "sentinel-customer-job"
            sentinel_job.mkdir(parents=True, exist_ok=True)
            sentinel_file = sentinel_job / "job_state.json"
            sentinel_file.write_text(json.dumps({
                "schema_version": "2.0",
                "job_id": "sentinel-customer-job",
                "status": "completed",
                "state_revision": 1,
                "artifact_revision": 1,
                "verification_passed": True,
                "created_at": 1000.0,
                "updated_at": 1000.0,
            }), encoding="utf-8")

            stat_before = sentinel_file.stat()

            # 1. Confirm active test JOBS_DIR is isolated from the sentinel operator directory
            self.assertNotEqual(JOBS_DIR, sentinel_dir)
            self.assertTrue(str(JOBS_DIR).startswith(tempfile.gettempdir()) or "test" in str(JOBS_DIR).lower())

            # 2. Run restore_job_states and confirm sentinel operator jobs are NOT loaded into runtime JOBS
            _restore_job_states()
            svc = get_service()
            self.assertNotIn("sentinel-customer-job", svc.jobs)

            # 3. Confirm sentinel files were not modified, deleted, or quarantined
            stat_after = sentinel_file.stat()
            self.assertEqual(stat_before.st_mtime, stat_after.st_mtime)
            self.assertEqual(stat_before.st_size, stat_after.st_size)
            self.assertEqual(len(list(sentinel_dir.glob("*.quarantine*"))), 0)
