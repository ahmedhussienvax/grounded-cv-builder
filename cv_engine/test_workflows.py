"""Offline workflow regressions with synthetic candidate material and LLM replies."""

import contextlib
import io
import json
import tempfile

from ._test_storage import configure_test_storage

configure_test_storage()

import threading
import unittest
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from . import server
from .__main__ import run
from .pipeline import JobState, run_pipeline
from .verifier import verify_cv


SOURCE = """# Jane Doe
jane@example.test | +20 1234567890 | Cairo, Egypt
linkedin.com/in/jane-doe
PROFESSIONAL SUMMARY
Software engineer delivering reliable applications.
PROFESSIONAL EXPERIENCE
SOFTWARE ENGINEER
Organization: Acme Corp | Period: 2020-2024
- Reduced processing time by 10%.
EDUCATION
Bachelor of Science, Example University
KEY COMPETENCIES
Python, Testing
""" + ("\n- Built reliable services with Python and documented operations for the support team to maintain application quality.\n" * 12)
JD = "Python engineer required for reliable applications and testing. " * 12
OPTIONS = dict(provider="ollama", tone="professional", base_url="", model="",
               skip_research=True, generate_pdf=False)


def seed_folder(folder, include_jd=True):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "old_cv.txt").write_text(SOURCE, encoding="utf-8")
    if include_jd:
        (folder / "job_description.txt").write_text(JD, encoding="utf-8")


class TestPipelineWorkflows(unittest.TestCase):
    def test_cli_success_then_fabricated_rerun_removes_previous_deliverables(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            folder = Path(directory)
            seed_folder(folder)
            with patch("cv_engine.rewriter._call_llm", return_value=SOURCE):
                self.assertEqual(run(directory, True, True, "ollama"), 0)
            self.assertTrue((folder / "output/cv_tailored.docx").is_file())
            with patch("cv_engine.rewriter._call_llm", return_value=SOURCE.replace("10%", "90%")):
                self.assertEqual(run(directory, True, True, "ollama"), 3)
            for extension in ("md", "docx", "pdf"):
                self.assertFalse((folder / f"output/cv_tailored.{extension}").exists())
            self.assertTrue((folder / "output/verification_report.md").is_file())

    def test_pipeline_failure_withholds_outputs_and_does_not_persist_provider_secret(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            folder = Path(directory)
            seed_folder(folder)
            secret = "synthetic-secret-not-for-persistence"
            job = JobState("failure", folder)
            job.options = OPTIONS.copy()
            with patch("cv_engine.rewriter._call_llm", side_effect=RuntimeError(secret)):
                run_pipeline(job, job.options, secret)
            self.assertEqual(job.status, "failed")
            self.assertNotIn(secret, (folder / "job_state.json").read_text())
            self.assertFalse(job.verification_passed)

    def test_restore_recovers_audit_and_marks_interrupted_jobs_failed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for status in ("completed", "running"):
                folder = root / status
                folder.mkdir()
                job = JobState(status, folder)
                job.status = status
                job.verification_passed = True
                job.coverage_ok = True
                job.cv_markdown = "Company: Acme"
                job.claims = [{"category": "company", "value": "Acme", "verified": True}]
                job._persist()
            with patch.object(server, "JOBS_DIR", root), patch.object(server, "JOBS", {}):
                server._restore_job_states()
                restored = server.JOBS["completed"]
                self.assertEqual(restored.cv_markdown, "Company: Acme")
                self.assertTrue(restored.claims[0]["verified"])
                self.assertEqual(server.JOBS["running"].status, "failed")

    def test_queue_is_bounded_and_rejects_duplicate_jobs_then_releases_capacity(self):
        entered = threading.Event()
        release = threading.Event()

        def llm_reply(*args, **kwargs):
            entered.set()
            if not release.wait(10):
                raise TimeoutError("Test provider was not released")
            return SOURCE

        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            jobs = []
            for index in range(3):
                folder = Path(directory) / str(index)
                seed_folder(folder)
                job = JobState(str(index), folder)
                job.options = OPTIONS.copy()
                jobs.append(job)
            admission = threading.BoundedSemaphore(2)
            with ThreadPoolExecutor(max_workers=1) as executor, \
                    patch.object(server, "JOB_EXECUTOR", executor), \
                    patch.object(server, "JOB_ADMISSION", admission), \
                    patch("cv_engine.rewriter._call_llm", side_effect=llm_reply):
                try:
                    server._submit_job(jobs[0])
                    self.assertTrue(entered.wait(5))
                    with self.assertRaises(ValueError):
                        server._submit_job(jobs[0])
                    server._submit_job(jobs[1])
                    with self.assertRaises(RuntimeError):
                        server._submit_job(jobs[2])
                    self.assertEqual(jobs[2].status, "created")
                finally:
                    release.set()
                    executor.shutdown(wait=True)
                self.assertTrue(all(job.status == "completed" for job in jobs[:2]))
                self.assertTrue(admission.acquire(blocking=False))
                self.assertTrue(admission.acquire(blocking=False))
                admission.release()
                admission.release()

    def test_questionnaire_http_resume_completes_without_using_jd_as_evidence(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            folder = Path(directory)
            seed_folder(folder, include_jd=False)
            job = JobState("resume", folder)
            job.options = OPTIONS.copy()
            run_pipeline(job, job.options)
            self.assertEqual(job.status, "needs_info")
            httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.CVEngineHandler)
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            with ThreadPoolExecutor(max_workers=1) as executor, \
                    patch.object(server, "JOBS", {job.job_id: job}), \
                    patch.object(server, "JOB_EXECUTOR", executor), \
                    patch.object(server, "JOB_ADMISSION", threading.BoundedSemaphore(2)), \
                    patch("cv_engine.rewriter._call_llm", return_value=SOURCE):
                try:
                    payload = json.dumps({"job_id": job.job_id, "answers": {
                        "Job description provided": JD + " Kubernetes is required."
                    }}).encode()
                    request = urllib.request.Request(
                        f"http://127.0.0.1:{httpd.server_port}/api/submit-questionnaire",
                        data=payload, headers={"Content-Type": "application/json", "X-CV-Engine-Token": server.get_service().browser_token},
                    )
                    with urllib.request.urlopen(request, timeout=10) as response:
                        self.assertEqual(response.status, 200)
                    executor.shutdown(wait=True)
                    self.assertEqual(job.status, "completed", job.error_message)
                    self.assertNotIn("Kubernetes", (folder / "source_evidence.txt").read_text())
                    self.assertIn("Kubernetes", (folder / "target_job_description.txt").read_text())
                    with self.assertRaises(urllib.error.HTTPError) as duplicate:
                        urllib.request.urlopen(request, timeout=10)
                    self.assertEqual(duplicate.exception.code, 409)
                    duplicate.exception.close()
                finally:
                    httpd.shutdown()
                    httpd.server_close()

    def test_reformat_failure_never_releases_partially_updated_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            seed_folder(folder)
            output = folder / "output"
            output.mkdir()
            (output / "cv_tailored.pdf").write_bytes(b"old PDF")
            job = JobState("reformat", folder)
            job.status = "completed"
            job.verification_passed = job.coverage_ok = True
            with patch("cv_engine.pipeline.md_to_docx", side_effect=OSError("disk full")):
                response, status = server.reformat_job(job, SOURCE)
            self.assertEqual(status, 500)
            self.assertFalse(response["verification_passed"])
            self.assertEqual(job.status, "failed")
            self.assertFalse((output / "cv_tailored.pdf").exists())

    def test_metric_direction_cannot_be_changed_using_shared_numbers_and_nouns(self):
        report = verify_cv("Annual revenue grew by 10%", "Annual revenue fell by 10%")
        self.assertFalse(report.passed)

    def test_upload_rejects_endpoint_key_mixing_then_completes_valid_job(self):
        boundary = "cv-engine-synthetic-boundary"

        def multipart(extra_fields):
            fields = {"provider": "ollama", "skip_research": "true",
                      "generate_pdf": "false", "jd_text": JD, **extra_fields}
            parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'
                     for key, value in fields.items()]
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="cv_file"; filename="cv.txt"\r\nContent-Type: text/plain\r\n\r\n{SOURCE}\r\n--{boundary}--\r\n')
            return "".join(parts).encode()

        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.CVEngineHandler)
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            with ThreadPoolExecutor(max_workers=1) as executor, \
                    patch.object(server, "JOBS_DIR", Path(directory)), \
                    patch.object(server, "JOBS", {}), \
                    patch.object(server, "JOB_EXECUTOR", executor), \
                    patch.object(server, "JOB_ADMISSION", threading.BoundedSemaphore(2)), \
                    patch("cv_engine.rewriter._call_llm", return_value=SOURCE):
                try:
                    base = f"http://127.0.0.1:{httpd.server_port}"
                    bad = urllib.request.Request(base + "/api/run", data=multipart({
                        "provider": "openai", "base_url": "https://untrusted.example/v1"
                    }), headers={"Content-Type": f"multipart/form-data; boundary={boundary}", "X-CV-Engine-Token": server.get_service().browser_token})
                    with self.assertRaises(urllib.error.HTTPError) as rejected:
                        urllib.request.urlopen(bad, timeout=10)
                    self.assertEqual(rejected.exception.code, 400)
                    rejected.exception.close()
                    request = urllib.request.Request(base + "/api/run", data=multipart({}),
                        headers={"Content-Type": f"multipart/form-data; boundary={boundary}", "X-CV-Engine-Token": server.get_service().browser_token})
                    with urllib.request.urlopen(request, timeout=10) as response:
                        job_id = json.load(response)["job_id"]
                    executor.shutdown(wait=True)
                    with urllib.request.urlopen(base + "/api/results?job_id=" + job_id, timeout=10) as response:
                        result = json.load(response)
                    self.assertTrue(result["deliverables_available"])
                    self.assertFalse(result["pdf_available"])
                    with urllib.request.urlopen(base + "/api/download?job_id=" + job_id + "&file=cv_tailored.docx", timeout=10) as response:
                        self.assertTrue(response.read().startswith(b"PK"))
                finally:
                    httpd.shutdown()
                    httpd.server_close()


if __name__ == "__main__":
    unittest.main()
