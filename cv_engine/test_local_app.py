"""Offline local launch/session regressions using temporary stores and real HTTP."""

import contextlib
import io
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ._test_storage import configure_test_storage

configure_test_storage()

from .config import EngineConfig
from .local_app import dashboard_identity, matching_dashboard, wait_for_dashboard
from .server import create_server, start_server
from .service import InvalidJobStateError, JobService


class TestDashboardSession(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="cv_session_")
        self.addCleanup(temporary.cleanup)
        self.service = JobService(Path(temporary.name), EngineConfig(llm_provider="ollama"))
        self.httpd = create_server(port=0, service=self.service)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.service.stop)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        with urllib.request.urlopen(self.url) as response:
            page = response.read().decode()
        self.token = re.search(r'name="cv-engine-token" content="([^"]+)"', page).group(1)

    def post(self, path, headers):
        request = urllib.request.Request(self.url + path, data=b"{}",
                                         headers={"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(request, timeout=3) as response:
                return response.status, json.load(response)
        except urllib.error.HTTPError as response:
            with response:
                return response.code, json.load(response)

    def test_missing_stale_and_cross_site_tokens_cannot_mutate_or_stop(self):
        cases = ({}, {"X-CV-Engine-Token": "previous-session"},
                 {"X-CV-Engine-Token": "é"},
                 {"X-CV-Engine-Token": self.token, "Origin": "https://unrelated.example"})
        for path in ("/api/shutdown", "/api/delete-job", "/api/run"):
            for headers in cases:
                with self.subTest(path=path, headers=headers):
                    status, _ = self.post(path, headers)
                    self.assertEqual(status, 403)
        self.assertTrue(matching_dashboard(self.url, dashboard_identity(self.service.jobs_dir)))

    def test_busy_shutdown_preserves_admission_then_idle_shutdown_stops_http(self):
        permit = self.service.admission.try_acquire()
        try:
            status, response = self.post("/api/shutdown", {"X-CV-Engine-Token": self.token})
            self.assertEqual((status, response["code"]), (409, "ENGINE_BUSY"))
            self.assertTrue(matching_dashboard(self.url, dashboard_identity(self.service.jobs_dir)))
            self.assertTrue(self.service.storage_lock.is_held)
        finally:
            permit.release()
        status, response = self.post("/api/shutdown", {"X-CV-Engine-Token": self.token})
        self.assertEqual((status, response["status"]), (202, "stopping"))
        self.thread.join(3)
        self.assertFalse(self.thread.is_alive())
        with self.assertRaises(InvalidJobStateError):
            self.service.delete_job("unsubmitted-synthetic-job")
        self.service.stop()
        self.assertFalse(self.service.storage_lock.is_held)


class TestLocalLauncher(unittest.TestCase):
    @unittest.skipUnless(os.name == "nt", "Windows launcher integration")
    def test_launch_from_another_directory_reuses_only_its_store_and_stops_cleanly(self):
        project = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory(prefix="cv launch ") as directory:
            root = Path(directory)
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                port = listener.getsockname()[1]
            url = f"http://127.0.0.1:{port}"
            env = {**os.environ, "CV_ENGINE_JOBS_DIR": str(root / "jobs"), "CV_ENGINE_PORT": str(port),
                   "CV_ENGINE_RETENTION_DAYS": "0", "CV_ENGINE_LLM_PROVIDER": "ollama"}
            command = ["cmd.exe", "/d", "/c", str(project / "start.cmd"), "--no-browser"]
            with (root / "launch.log").open("w", encoding="utf-8") as log:
                child = subprocess.Popen(command, cwd=root, env=env, stdout=log, stderr=log)
                try:
                    wait_for_dashboard(url, dashboard_identity(root / "jobs"))
                    reused = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True, timeout=10)
                    self.assertEqual(reused.returncode, 0, reused.stderr + reused.stdout)
                    self.assertIn("Reusing CV Engine", reused.stdout)
                    foreign = subprocess.run([sys.executable, "-m", "cv_engine", "--ui", "--no-browser", "--port", str(port)],
                                             cwd=project, env={**env, "CV_ENGINE_JOBS_DIR": str(root / "other")},
                                             capture_output=True, text=True, timeout=10)
                    self.assertEqual(foreign.returncode, 1, foreign.stderr + foreign.stdout)
                    self.assertIn("Another app or CV Engine workspace", foreign.stderr)
                    self.assertTrue(matching_dashboard(url, dashboard_identity(root / "jobs")))
                finally:
                    with urllib.request.urlopen(url, timeout=3) as response:
                        page = response.read().decode()
                    token = re.search(r'name="cv-engine-token" content="([^"]+)"', page).group(1)
                    request = urllib.request.Request(url + "/api/shutdown", data=b"{}",
                                                     headers={"Content-Type": "application/json", "X-CV-Engine-Token": token})
                    with urllib.request.urlopen(request, timeout=3):
                        pass
                    child.wait(timeout=10)
                self.assertEqual(child.returncode, 0, (root / "launch.log").read_text(encoding="utf-8"))

    def test_unrelated_service_and_redirect_are_refused_without_storage_lock(self):
        class ForeignService(BaseHTTPRequestHandler):
            redirect = False

            def log_message(self, *args):
                pass

            def do_GET(self):
                self.send_response(302 if self.redirect else 200)
                self.send_header("Location", "https://unrelated.example")
                self.end_headers()
                self.wfile.write(b'{"status":"ready","app_id":"another-app"}')

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), ForeignService)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            store = Path(directory) / "jobs"
            service = JobService(store, EngineConfig(llm_provider="ollama"))
            try:
                for redirect in (False, True):
                    with self.subTest(redirect=redirect):
                        ForeignService.redirect = redirect
                        with self.assertRaises(ValueError):
                            start_server(port=httpd.server_port, open_browser=False, service=service)
                        self.assertFalse(service.storage_lock.is_held)
                        self.assertFalse(store.exists())
            finally:
                service.stop()
