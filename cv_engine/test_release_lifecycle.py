"""Release regressions using owned storage, real workers and synthetic provider replies."""

import contextlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import threading
import time
import unittest
import urllib.request
from unittest.mock import patch

from ._test_storage import configure_test_storage

configure_test_storage()

from .artifacts import load_manifest, publish_revision
from .ats import extract_jd_keywords, score_cv_against_jd
from .config import EngineConfig
from .pipeline import run_pipeline
from .server import create_server
from .service import InvalidJobStateError, JobService
from .state import JobState, SharedStorageLockError, StateError, StorageDirectoryLock
from .transport import ParsedMultipart, UploadedFile


SOURCE = """# Maya Noor
maya@example.test | +201012345678
EDUCATION
Bachelor of Science, Example University, 2025
SKILLS
Python, SQL
PROJECTS
- Built a Python application for student scheduling and documented the complete installation workflow.
"""
JD = "SQL required for software development. " * 12
OPTIONS = {"provider": "ollama", "skip_research": True, "generate_pdf": False}


class TestReleaseLifecycle(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        output = contextlib.redirect_stdout(io.StringIO())
        output.__enter__()
        self.addCleanup(output.__exit__, None, None, None)

    def service(self, name="store", **options):
        cfg = EngineConfig(llm_provider="ollama", max_workers=1, max_loaded_jobs=4)
        for key, value in options.items():
            setattr(cfg, key, value)
        service = JobService(self.root / name, cfg)
        service.start(restore=False)
        self.addCleanup(service.stop)
        return service

    def seed(self, service, name, status="completed", cached=True):
        folder = service.jobs_dir / name
        folder.mkdir()
        (folder / "old_cv.txt").write_text(SOURCE, encoding="utf-8")
        (folder / "job_description.txt").write_text(JD, encoding="utf-8")
        job = JobState(name, folder)
        job.options = dict(OPTIONS)
        job.status = status
        job._persist()
        if cached:
            with service.jobs_lock:
                service._cache_job_locked(job)
        return job

    def verified(self, service, name="job"):
        job = self.seed(service, name, status="created")
        with patch("cv_engine.rewriter._call_llm", side_effect=[SOURCE, "# Roadmap\nConfirm requirements with the client."]):
            run_pipeline(job, job.options)
        self.assertEqual(job.status, "completed")
        return job

    def test_request_pin_survives_eviction_and_retired_state_cannot_write(self):
        service = self.service()
        job = self.seed(service, "oldest")
        before = (job.job_dir / "job_state.json").read_bytes()
        for index in range(3):
            self.seed(service, f"cached-{index}")
        with service.job_mutation(job):
            self.seed(service, "churn")
            self.assertIs(service.get_job(job.job_id), job)
            with self.assertRaises(InvalidJobStateError):
                service.delete_job(job.job_id)
        self.seed(service, "after-request")
        response, status = service.reformat_job(job, SOURCE)
        self.assertEqual((status, response["code"]), (409, "JOB_STALE"))
        with self.assertRaises(StateError):
            job._persist()
        self.assertEqual((job.job_dir / "job_state.json").read_bytes(), before)
        restored = service.get_job(job.job_id)
        self.assertIsNot(restored, job)
        self.assertEqual(restored.status, "completed")

    def test_direct_reformat_preserves_cli_folders_and_attaches_owned_store_jobs(self):
        service = self.service()
        for location in ("cli", "store"):
            with self.subTest(location=location):
                if location == "store":
                    job = self.seed(service, "direct", status="created", cached=False)
                else:
                    folder = self.root / "cli"
                    folder.mkdir()
                    (folder / "old_cv.txt").write_text(SOURCE, encoding="utf-8")
                    (folder / "job_description.txt").write_text(JD, encoding="utf-8")
                    job = JobState("cli", folder)
                    job.options = dict(OPTIONS)
                with patch("cv_engine.rewriter._call_llm", side_effect=[SOURCE, "# Roadmap\nConfirm requirements."]):
                    run_pipeline(job, job.options)
                response, status = service.reformat_job(job, SOURCE)
                self.assertEqual(status, 200, response)
                self.assertTrue((job.job_dir / "output/cv_tailored.docx").is_file())
                if location == "store":
                    self.assertIs(service.get_job(job.job_id), job)
                else:
                    self.assertIsNone(service.get_job(job.job_id))

    def test_initial_worker_keeps_terminal_job_attached_until_final_persistence(self):
        service = self.service()
        entered, release = threading.Event(), threading.Event()
        original_write = Path.write_text

        def write_text(path, text, *args, **kwargs):
            if path.name.startswith("job_state.json.tmp.") and not entered.is_set():
                snapshot = json.loads(text)
                if snapshot["status"] == "completed" and "step-7" in snapshot["completed_steps"]:
                    entered.set()
                    if not release.wait(10):
                        raise TimeoutError("Synthetic persistence boundary was not released")
            return original_write(path, text, *args, **kwargs)

        parsed = ParsedMultipart(
            fields={"jd_text": JD},
            files={"cv_file": [UploadedFile("cv_file", "source.txt", "source.txt", SOURCE.encode())]},
            bytes_read=len(SOURCE),
        )
        with patch.object(Path, "write_text", write_text), patch(
            "cv_engine.rewriter._call_llm", side_effect=[SOURCE, "# Roadmap\nConfirm requirements."]
        ):
            job, _ = service.submit_job(parsed, dict(OPTIONS))
            try:
                self.assertTrue(entered.wait(5))
                for index in range(4):
                    self.seed(service, f"churn-{index}")
                self.assertIs(service.get_job(job.job_id), job)
                with self.assertRaises(ValueError):
                    service.stop(wait=False)
                self.assertTrue(service.storage_lock.is_held)
            finally:
                release.set()
                service.admission.executor.submit(lambda: None).result(timeout=5)
        saved = json.loads((job.job_dir / "job_state.json").read_text(encoding="utf-8"))
        self.assertIn("step-7", saved["completed_steps"])
        service.delete_job(job.job_id)
        self.assertFalse(job.job_dir.exists())
        with self.assertRaises(StateError):
            job._persist()
        self.assertFalse(job.job_dir.exists())

    def test_roadmap_reservation_failures_restore_state_artifacts_and_capacity(self):
        for failure in ("persistence", "executor"):
            with self.subTest(failure=failure):
                service = self.service(failure)
                job = self.verified(service)
                job.roadmap_status = "failed"
                job.roadmap_error = "Synthetic previous failure"
                job._persist()
                before = (job.job_dir / "output/manifest.json").read_bytes()
                original_write = Path.write_text
                failed = False

                def fail_reservation(path, text, *args, **kwargs):
                    nonlocal failed
                    if path.name.startswith("job_state.json.tmp.") and '"status": "generating_roadmap"' in text and not failed:
                        failed = True
                        raise OSError("Synthetic disk full")
                    return original_write(path, text, *args, **kwargs)

                if failure == "executor":
                    service.admission.executor.shutdown()
                    boundary = contextlib.nullcontext()
                    error = RuntimeError
                else:
                    boundary = patch.object(Path, "write_text", fail_reservation)
                    error = OSError
                with boundary, self.assertRaises(error):
                    service.retry_roadmap(job, job.artifact_revision)
                saved = json.loads((job.job_dir / "job_state.json").read_text(encoding="utf-8"))
                self.assertEqual(saved["status"], "completed")
                self.assertTrue(saved["verification_passed"])
                self.assertEqual(saved["roadmap_status"], "failed")
                self.assertEqual(saved["roadmap_error"], "Synthetic previous failure")
                self.assertIsNone(getattr(job, "active_operation_token", None))
                self.assertEqual((job.job_dir / "output/manifest.json").read_bytes(), before)
                permits = [service.admission.try_acquire() for _ in range(service.config.max_admitted_jobs)]
                try:
                    self.assertTrue(all(permits))
                    self.assertIsNone(service.admission.try_acquire())
                finally:
                    for permit in permits:
                        if permit is not None:
                            permit.release()

    def test_shutdown_keeps_storage_lock_until_slow_retention_finishes(self):
        entered, release, stopped = threading.Event(), threading.Event(), threading.Event()
        original_remove = shutil.rmtree

        def remove(directory, *args, **kwargs):
            if Path(directory).name.startswith(".deleting_"):
                entered.set()
                if not release.wait(15):
                    raise TimeoutError("Synthetic deletion boundary was not released")
            return original_remove(directory, *args, **kwargs)

        with patch("cv_engine.service.shutil.rmtree", remove):
            service = self.service(retention_days=1, cleanup_interval_s=.01)
            job = self.seed(service, "expired")
            with service.job_access(job.job_id):
                saved = json.loads((job.job_dir / "job_state.json").read_text(encoding="utf-8"))
                saved["updated_at"] = 0
                (job.job_dir / "job_state.json").write_text(json.dumps(saved), encoding="utf-8")
                job.updated_at = 0
            stop_thread = None
            try:
                self.assertTrue(entered.wait(5))
                stop_thread = threading.Thread(target=lambda: (service.stop(), stopped.set()))
                stop_thread.start()
                self.assertFalse(stopped.wait(5.2))
                contender = StorageDirectoryLock(service.jobs_dir)
                with self.assertRaises(SharedStorageLockError):
                    contender.acquire()
            finally:
                release.set()
                if stop_thread is not None:
                    stop_thread.join(timeout=5)
        self.assertTrue(stopped.is_set())
        contender = StorageDirectoryLock(service.jobs_dir)
        contender.acquire()
        contender.release()
        self.assertFalse(job.job_dir.exists())

    def test_retention_tolerates_disappearance_after_filesystem_enumeration(self):
        service = self.service(retention_days=1)
        gone = self.seed(service, "gone")
        remaining = self.seed(service, "remaining")
        original_glob = Path.glob
        deleted = False

        def glob(directory, pattern, **kwargs):
            nonlocal deleted
            paths = tuple(original_glob(directory, pattern, **kwargs))
            for path in paths:
                if directory == service.jobs_dir and pattern == "*/job_state.json" and path.parent.name == gone.job_id and not deleted:
                    deleted = True
                    service.delete_job(gone.job_id)
                yield path

        with patch.object(Path, "glob", glob):
            outcome = service.cleanup_expired(now=time.time() + 2 * 86400)
        self.assertEqual(outcome["deleted"], 1)
        self.assertEqual(outcome["failed"], 0)
        self.assertFalse(gone.job_dir.exists())
        self.assertFalse(remaining.job_dir.exists())
        later = self.seed(service, "later")
        self.assertEqual(service.cleanup_expired(now=time.time() + 2 * 86400)["deleted"], 1)
        self.assertFalse(later.job_dir.exists())

    def test_retention_skips_cache_pressure_then_removes_jobs_after_readers_finish(self):
        service = self.service(retention_days=1)
        jobs = [self.seed(service, f"pinned-{index}") for index in range(4)]
        overflow = self.seed(service, "overflow", cached=False)
        with contextlib.ExitStack() as readers:
            for job in jobs:
                readers.enter_context(service.job_access(job.job_id))
            self.assertEqual(service.cleanup_expired(now=time.time() + 2 * 86400)["deleted"], 0)
            self.assertTrue(overflow.job_dir.exists())
        self.assertEqual(service.cleanup_expired(now=time.time() + 2 * 86400)["deleted"], 5)
        self.assertTrue(all(not job.job_dir.exists() for job in [*jobs, overflow]))

    def test_blocked_revisions_use_new_draft_coverage_and_clear_old_research(self):
        cases = (
            ("pipeline-structure", "# Maya Noor", "blocked_structure"),
            ("pipeline-facts", SOURCE.replace("Python, SQL", "Python, Rust"), "blocked_hallucination"),
            ("reformat-structure", "# Maya Noor", "blocked_structure"),
        )
        for scenario, draft, expected_status in cases:
            with self.subTest(scenario=scenario):
                service = self.service(scenario)
                job = self.verified(service)
                prior = load_manifest(job.job_dir / "output")
                prior_path = job.job_dir / f"output/revisions/rev_{prior.artifact_revision}/manifest.json"
                prior_bytes = prior_path.read_bytes()
                job.research = {"company_name": "Previous synthetic company"}
                job._persist()
                if scenario.startswith("pipeline"):
                    with patch("cv_engine.rewriter._call_llm", return_value=draft):
                        run_pipeline(job, job.options)
                else:
                    _, status = service.reformat_job(job, draft)
                    self.assertEqual(status, 409)
                self.assertEqual(job.status, expected_status)
                expected = score_cv_against_jd(draft, extract_jd_keywords(JD))
                latest = load_manifest(job.job_dir / "output")
                self.assertEqual(latest.ats_after, expected.match_score_pct)
                self.assertEqual(latest.matched_keywords, expected.cv_matched)
                self.assertEqual(latest.audit_context["coverage_report"], expected.to_dict())
                self.assertEqual(latest.audit_context["research"], {})
                self.assertEqual(prior_path.read_bytes(), prior_bytes)

    def test_http_job_context_uses_request_endpoint_and_never_exposes_credentials(self):
        service = self.service(custom_base_url="https://server.example.test/v1", custom_api_key="synthetic-server-secret")
        job = self.seed(service, "context", status="blocked_structure")
        job.options = {"provider": "custom", "base_url": "https://request.example.test/v1", "model": "request-model", "api_key": "synthetic-request-secret"}
        job.requires_api_key = True
        job.cv_markdown = "# Synthetic draft"
        manifest = publish_revision(job.job_dir / "output", job.job_id, 1, job.state_revision,
                                    "source", "draft", False, False, ["Synthetic block"], [],
                                    {"draft_cv.md": job.cv_markdown})
        job.artifact_revision = manifest.artifact_revision
        job._persist()
        http = create_server(port=0, service=service)
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        expected = {"provider": "custom", "base_url": "https://request.example.test/v1", "model": "request-model", "requires_api_key": True}
        try:
            for endpoint in ("status", "results", "results&revision=1"):
                path, _, revision = endpoint.partition("&")
                url = f"http://127.0.0.1:{http.server_port}/api/{path}?job_id={job.job_id}"
                if revision:
                    url += "&" + revision
                with urllib.request.urlopen(url) as response:
                    payload = json.load(response)
                self.assertEqual(payload["job_context"], expected)
                self.assertNotIn("synthetic-server-secret", json.dumps(payload))
                self.assertNotIn("synthetic-request-secret", json.dumps(payload))
            job.options["base_url"] = ""
            with urllib.request.urlopen(f"http://127.0.0.1:{http.server_port}/api/status?job_id={job.job_id}") as response:
                self.assertEqual(json.load(response)["job_context"]["base_url"], "")
        finally:
            http.shutdown()
            http.server_close()
            thread.join(timeout=5)

    def test_restored_endpoint_context_redacts_legacy_credentials_without_changing_routing(self):
        endpoints = (
            "https://user:legacy-password@provider.example.test/v1?api_key=query-key",
            "HTTPS://user:legacy-password@provider.example.test/v1?token=query-key",
            "https://provider.example.test/v1/synthetic-server-secret",
            "https://[",
            "https://user:synthetic password@provider.example.test/v1",
            "https:user:synthetic-password@provider.example.test/v1",
            "https://user:legacy-password@provider.example.test/<v1>",
            "https://user:legacy-password@provider.example.test:invalid/v1",
        )
        for index, endpoint in enumerate(endpoints):
            with self.subTest(endpoint=index):
                service = self.service(f"legacy-{index}", custom_api_key="synthetic-server-secret")
                job = self.seed(service, "legacy", status="blocked_structure")
                job.options = {"provider": "custom", "base_url": endpoint, "model": "legacy-model"}
                job.requires_api_key = True
                job._persist()
                service.stop()
                restored = JobService(service.jobs_dir, service.config)
                restored.start()
                self.addCleanup(restored.stop)
                http = create_server(port=0, service=restored)
                thread = threading.Thread(target=http.serve_forever, daemon=True)
                thread.start()
                try:
                    for route in ("status", "results", "review"):
                        with urllib.request.urlopen(f"http://127.0.0.1:{http.server_port}/api/{route}?job_id=legacy") as response:
                            context = json.load(response)["job_context"]
                        serialized = json.dumps(context)
                        for secret in ("legacy-password", "query-key", "synthetic-server-secret", "synthetic password", "synthetic-password"):
                            self.assertNotIn(secret, serialized)
                        self.assertEqual(context["provider"], "custom")
                        self.assertEqual(context["model"], "legacy-model")
                    self.assertEqual(restored.get_job("legacy").options["base_url"], endpoint)
                    saved = json.loads((job.job_dir / "job_state.json").read_text(encoding="utf-8"))
                    self.assertEqual(saved["options"]["base_url"], endpoint)
                finally:
                    http.shutdown()
                    http.server_close()
                    thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
