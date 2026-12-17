"""Independent Batch D regressions using isolated real services, sockets and futures."""

import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from unittest.mock import patch

from .artifacts import load_manifest, publish_revision
from .config import EngineConfig
from .server import create_server
from .service import JobService
from .state import JobState, StorageDirectoryLock, load_or_quarantine_state


class TestReviewedCoreIntegrity(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.service = JobService(self.root, EngineConfig(llm_provider="ollama", max_workers=1))
        self.service.start(restore=False)
        self.http = None

    def tearDown(self):
        if self.http:
            self.http.shutdown()
            self.http.server_close()
            self.http_thread.join(timeout=3)
        self.service.stop()
        self.temp.cleanup()

    def job(self, name="job"):
        folder = self.root / name
        folder.mkdir()
        job = JobState(name, folder)
        job.options = {"generate_pdf": False}
        self.service.jobs[name] = job
        return job

    def publish(self, job, revision=1, **changes):
        options = dict(
            output_dir=job.job_dir / "output", job_id=job.job_id,
            artifact_revision=revision, state_revision=1, source_revision="source",
            draft_revision="draft", verification_passed=True, structural_valid=True,
            blocking_issues=[], exclusion_issues=[],
            files_to_publish={"draft_cv.md": "verified preview", "cv_tailored.docx": b"verified bytes"},
        )
        options.update(changes)
        manifest = publish_revision(**options)
        job.status = "completed"
        job.verification_passed = job.coverage_ok = True
        job.artifact_revision = manifest.artifact_revision
        return manifest

    def start_http(self, **options):
        self.http = create_server("127.0.0.1", 0, service=self.service, **options)
        self.http_thread = threading.Thread(target=self.http.serve_forever, daemon=True)
        self.http_thread.start()
        return f"http://127.0.0.1:{self.http.server_port}"

    def test_resume_executor_failure_restores_persisted_state_and_answers(self):
        job = self.job()
        job.status = "needs_info"
        answers = job.job_dir / "questionnaire_answers.txt"
        answers.write_text(json.dumps({"Skills / technical proficiency": "old"}), encoding="utf-8")
        job._persist()
        with patch.object(self.service.admission.executor, "submit", side_effect=RuntimeError("failure")):
            with self.assertRaises(RuntimeError):
                self.service.resume_questionnaire(job.job_id, {"Skills / technical proficiency": "new"})
        self.assertEqual(job.status, "needs_info")
        self.assertEqual(json.loads(answers.read_text())["Skills / technical proficiency"], "old")
        restored = load_or_quarantine_state(job.job_dir / "job_state.json")
        self.assertEqual(restored.status, "needs_info")
        self.assertNotIn("Questionnaire answers received", "\n".join(restored.logs))
        self.assertEqual(self.service.admission._admitted_count, 0)

    def test_reformat_submission_failure_restores_verified_snapshot(self):
        job = self.job()
        job.status = "completed"
        job.verification_passed = job.coverage_ok = True
        job._persist()
        with patch.object(self.service.admission.executor, "submit", side_effect=RuntimeError("failure")):
            _, status = self.service.reformat_job(job, "draft")
        self.assertEqual(status, 500)
        restored = load_or_quarantine_state(job.job_dir / "job_state.json")
        self.assertEqual(restored.status, "completed")
        self.assertTrue(restored.verification_passed)
        self.assertEqual(self.service.admission._admitted_count, 0)

    def test_queued_timeout_cancels_real_future_and_restores_snapshot(self):
        job = self.job()
        job.status = "completed"
        job.verification_passed = True
        entered, release = threading.Event(), threading.Event()
        blocker = self.service.admission.executor.submit(lambda: (entered.set(), release.wait(5)))
        self.assertTrue(entered.wait(2))
        original_submit = self.service.admission.executor.submit
        queued = []

        def submit(*args, **kwargs):
            future = original_submit(*args, **kwargs)
            result = future.result
            future.result = lambda timeout=None: result(timeout=0.02)
            queued.append(future)
            return future

        try:
            with patch.object(self.service.admission.executor, "submit", side_effect=submit):
                response, status = self.service.reformat_job(job, "draft")
            self.assertEqual((status, response["code"]), (504, "QUEUE_TIMEOUT"))
            self.assertTrue(queued[0].cancelled())
            self.assertEqual(job.status, "completed")
            self.assertTrue(job.verification_passed)
            self.assertEqual(self.service.admission._admitted_count, 0)
            self.assertFalse((job.job_dir / "output").exists())
        finally:
            release.set()
            blocker.result(timeout=3)

    def test_running_timeout_retains_ownership_until_real_worker_finishes(self):
        job = self.job()
        (job.job_dir / "source_evidence.txt").write_text("Jane Doe", encoding="utf-8")
        entered, release = threading.Event(), threading.Event()
        original_execute = self.service._execute_reformat
        original_submit = self.service.admission.executor.submit
        pending = []

        def execute(*args, **kwargs):
            entered.set()
            release.wait(5)
            return original_execute(*args, **kwargs)

        def submit(*args, **kwargs):
            future = original_submit(*args, **kwargs)
            result = future.result
            self.assertTrue(entered.wait(2))
            future.result = lambda timeout=None: result(timeout=0.02)
            pending.append(result)
            return future

        try:
            with patch.object(self.service, "_execute_reformat", side_effect=execute), patch.object(
                self.service.admission.executor, "submit", side_effect=submit
            ):
                response, status = self.service.reformat_job(job, "Invalid draft")
                self.assertEqual((status, response["code"]), (504, "EXECUTION_TIMEOUT"))
                self.assertEqual(job.status, "reformatting")
                self.assertEqual(self.service.reformat_job(job, "Retry")[1], 409)
                self.assertEqual(self.service.admission._admitted_count, 1)
                release.set()
                pending[0](timeout=3)
            self.assertEqual(job.status, "blocked_structure")
            self.assertIsNone(job.active_operation_token)
            self.assertEqual(self.service.admission._admitted_count, 0)
        finally:
            release.set()

    def test_manifest_identity_paths_and_missing_pointer_fail_closed(self):
        job = self.job()
        self.publish(job)
        output = job.job_dir / "output"
        pointer = output / "manifest.json"
        original = json.loads(pointer.read_text())
        for mutate in (
            lambda m: m["artifacts"]["cv_tailored.docx"].update(relative_path="revisions/rev_2/cv_tailored.docx"),
            lambda m: m["artifacts"]["cv_tailored.docx"].update(filename="other.docx"),
            lambda m: m.update(legacy_audit_unavailable="false"),
        ):
            with self.subTest(mutate=mutate):
                manifest = json.loads(json.dumps(original))
                mutate(manifest)
                pointer.write_text(json.dumps(manifest), encoding="utf-8")
                self.assertIsNone(load_manifest(output))
        pointer.unlink()
        self.assertIsNone(load_manifest(output))
        self.assertIsNotNone(load_manifest(output, revision=1))
        revision_file = output / "revisions/rev_1/manifest.json"
        invalid = json.loads(revision_file.read_text())
        invalid["artifact_revision"] = 2
        revision_file.write_text(json.dumps(invalid))
        self.assertIsNone(load_manifest(output, revision=1))

    def test_current_preview_rejects_corrupt_manifest_and_tampered_text(self):
        job = self.job()
        self.publish(job)
        base = self.start_http()
        url = base + "/api/results?job_id=job"
        with urllib.request.urlopen(url, timeout=3) as response:
            self.assertEqual(json.load(response)["cv_markdown"], "verified preview")
        output = job.job_dir / "output"
        (output / "revisions/rev_1/draft_cv.md").write_text("tampered")
        with self.assertRaises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(url, timeout=3)
        self.assertEqual(error.exception.code, 403)
        error.exception.close()
        (output / "manifest.json").write_text("{broken")
        with self.assertRaises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(url, timeout=3)
        self.assertEqual(error.exception.code, 403)
        error.exception.close()

    def test_explicit_revision_requires_structural_and_exclusion_release_gates(self):
        job = self.job()
        self.publish(job, structural_valid=False, blocking_issues=["Missing skills"])
        base = self.start_http()
        with urllib.request.urlopen(base + "/api/results?job_id=job&revision=1", timeout=3) as response:
            result = json.load(response)
        self.assertFalse(result["deliverables_available"])
        self.assertEqual(result["cv_markdown"], "")
        self.assertEqual(result["draft_markdown"], "verified preview")

    def test_request_capacity_remains_held_until_real_handler_completes(self):
        self.start_http(max_active_requests=1, request_timeout=2)
        first = socket.create_connection(self.http.server_address, timeout=2)
        try:
            first.sendall(b"GET / HTTP/1.1\r\nHost: local\r\n")
            deadline = time.monotonic() + 2
            while self.http._active_req_sem._value and time.monotonic() < deadline:
                time.sleep(0.005)
            with socket.create_connection(self.http.server_address, timeout=2) as second:
                second.sendall(b"GET / HTTP/1.0\r\n\r\n")
                self.assertIn(b"503", second.recv(4096))
        finally:
            first.sendall(b"\r\n")
            while first.recv(65536):
                pass
            first.close()

    def test_storage_lock_keeps_stable_inode_and_excludes_other_processes(self):
        storage = self.root / "separate-storage"
        lock = StorageDirectoryLock(storage)
        child = (
            "import sys; from pathlib import Path; "
            "from cv_engine.state import StorageDirectoryLock, SharedStorageLockError; "
            "lock=StorageDirectoryLock(Path(sys.argv[1])); "
            "\ntry: lock.acquire()"
            "\nexcept SharedStorageLockError: print('BLOCKED')"
            "\nelse: print('ACQUIRED'); lock.release()"
        )
        lock.acquire()
        try:
            original_inode = lock.lock_file.stat().st_ino
            result = subprocess.run([sys.executable, "-c", child, str(storage)], capture_output=True, text=True, timeout=5)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), "BLOCKED")
        finally:
            lock.release()
        self.assertTrue(lock.lock_file.is_file())
        self.assertEqual(lock.lock_file.stat().st_ino, original_inode)
        result = subprocess.run([sys.executable, "-c", child, str(storage)], capture_output=True, text=True, timeout=5)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "ACQUIRED")

    def test_slow_header_trickle_obeys_absolute_deadline(self):
        self.start_http(max_active_requests=1, request_timeout=0.12)
        with socket.create_connection(self.http.server_address, timeout=2) as client:
            client.sendall(b"GET / HTTP/1.1\r\nHost: ")
            started = time.monotonic()
            for _ in range(8):
                time.sleep(0.035)
                try:
                    client.sendall(b"x")
                except OSError:
                    break
            try:
                result = client.recv(4096)
            except OSError:
                result = b""
            self.assertEqual(result, b"")
            self.assertLess(time.monotonic() - started, 1)


if __name__ == "__main__":
    unittest.main()
