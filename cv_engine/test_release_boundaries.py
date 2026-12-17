"""Offline HTTP regressions for JSON limits and provider attempt budgets."""

import contextlib
import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ._test_storage import configure_test_storage

configure_test_storage()

from .budget import JobBudget
from .config import EngineConfig
from .rewriter import _call_llm
from .server import create_server
from .service import JobService


class TestJSONRequestBoundary(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="cv_json_boundary_")
        self.addCleanup(self.temporary.cleanup)
        self.service = JobService(Path(self.temporary.name), EngineConfig(llm_provider="ollama"))
        self.httpd = create_server(port=0, service=self.service)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.service.stop)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.base = f"http://127.0.0.1:{self.httpd.server_port}"

    def post(self, payload):
        request = urllib.request.Request(self.base + "/api/delete-job", data=payload,
                                         headers={"Content-Type": "application/json", "X-CV-Engine-Token": self.service.browser_token})
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                return response.status, json.load(response)
        except urllib.error.HTTPError as response:
            with response:
                return response.code, json.load(response)

    def test_excessive_json_nesting_returns_bounded_error_and_server_stays_ready(self):
        for opening, closing, middle in ((b"[", b"]", b"0"), (b'{"nested":', b"}", b"0")):
            for depth in (64, 5000):
                with self.subTest(opening=opening, depth=depth):
                    body = b'{"job_id":' + opening * depth + middle + closing * depth + b"}"
                    status, envelope = self.post(body)
                    self.assertEqual(status, 400)
                    self.assertEqual(envelope["code"], "INVALID_JSON")
                    self.assertTrue(envelope["correlation_id"])
                    self.assertLess(len(json.dumps(envelope)), 1000)
        with urllib.request.urlopen(self.base + "/ready", timeout=5) as response:
            self.assertEqual(response.status, 200)

    def test_json_strings_and_supported_nesting_remain_valid_requests(self):
        maximum_nesting = 0
        for _ in range(63):
            maximum_nesting = [maximum_nesting]
        for note in ('[{"escaped":"\\\""}]' * 1000, maximum_nesting):
            with self.subTest(note_type=type(note).__name__):
                body = json.dumps({"job_id": "missing-synthetic-job", "note": note}).encode()
                status, envelope = self.post(body)
                self.assertEqual(status, 404)
                self.assertNotEqual(envelope["code"], "INVALID_JSON")


class TestProviderAttemptBoundary(unittest.TestCase):
    def test_zero_allows_initial_provider_call_and_positive_limits_keep_paid_call_budget(self):
        successful_text = "Grounded synthetic CV content. " * 8
        # Conflicting URL digits make the status-classification regression from hosted CI deterministic.
        provider_path = "/models/404/503"
        cases = ((0, None, 1, 503, 1), (3, 0, 1, 503, 1), (1, None, None, 503, 1),
                 (3, None, None, 503, 3), (3, None, 2, 503, 2), (3, None, None, 401, 1),
                 (3, None, 2, None, 2))
        for configured, override, success_at, failure_status, expected_attempts in cases:
            with self.subTest(configured=configured, override=override, success_at=success_at, failure_status=failure_status):
                requests_received = []

                class Provider(BaseHTTPRequestHandler):
                    def log_message(self, *args):
                        pass

                    def do_POST(self):
                        self.rfile.read(int(self.headers["Content-Length"]))
                        requests_received.append(self.path)
                        accepted = len(requests_received) == success_at
                        if not accepted and failure_status is None:
                            self.close_connection = True
                            return
                        payload = json.dumps({"message": {"content": successful_text}, "done": True}).encode()
                        self.send_response(200 if accepted else failure_status)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(payload)))
                        self.end_headers()
                        self.wfile.write(payload)

                httpd = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
                threading.Thread(target=httpd.serve_forever, daemon=True).start()
                cfg = EngineConfig(llm_provider="ollama", ollama_model="synthetic-model", max_retries=configured,
                                   ollama_base_url=f"http://127.0.0.1:{httpd.server_port}{provider_path}")
                try:
                    with JobBudget(overall_timeout=10, sleep_fn=lambda delay: None), contextlib.redirect_stdout(io.StringIO()):
                        if success_at:
                            self.assertEqual(_call_llm("system", "synthetic candidate", max_retries=override, cfg=cfg), successful_text)
                        else:
                            from requests import HTTPError
                            with self.assertRaises(HTTPError):
                                _call_llm("system", "synthetic candidate", max_retries=override, cfg=cfg)
                    self.assertEqual(requests_received, [provider_path + "/api/chat"] * expected_attempts)
                finally:
                    httpd.shutdown()
                    httpd.server_close()


if __name__ == "__main__":
    unittest.main()
