"""Real local HTTP and storage boundaries for deletion, retention and cache recovery."""

import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request

from ._test_storage import configure_test_storage

configure_test_storage()

from .config import EngineConfig
from .service import JobService, InvalidJobStateError
from .server import create_server
from .state import JobState


class TestLocalPrivacy(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.service = JobService(self.root, EngineConfig(llm_provider="ollama", retention_days=1, max_loaded_jobs=4))
        self.addCleanup(self.service.admission.shutdown)

    def seed(self, identity, status="completed"):
        folder = self.root / identity
        folder.mkdir()
        job = JobState(identity, folder)
        job.status = status
        job._persist()
        (folder / "synthetic-source.txt").write_text("Synthetic personal material", encoding="utf-8")
        self.service.jobs[identity] = job
        return job

    def test_expiry_removes_inactive_files_and_preserves_active_jobs_and_readers(self):
        old = self.seed("old")
        active = self.seed("active", "running")
        reading = self.seed("reading")
        with self.service.job_access(reading.job_id):
            result = self.service.cleanup_expired(now=time.time() + 2 * 86400)
        self.assertEqual(result["deleted"], 1)
        self.assertFalse(old.job_dir.exists())
        self.assertTrue(active.job_dir.exists())
        self.assertTrue(reading.job_dir.exists())
        self.assertIsNone(self.service.get_job("old"))

    def test_default_retention_preserves_inactive_material_and_busy_deletion_is_rejected(self):
        self.service.config.retention_days = 0
        waiting = self.seed("waiting", "needs_info")
        active = self.seed("running", "running")
        self.assertEqual(self.service.cleanup_expired(now=time.time() + 999 * 86400)["deleted"], 0)
        self.assertTrue(waiting.job_dir.exists())
        with self.assertRaises(InvalidJobStateError):
            self.service.delete_job(active.job_id)

    def test_deletion_refuses_a_cli_folder_outside_owned_storage(self):
        outside = self.root.parent / (self.root.name + "-outside")
        outside.mkdir()
        self.addCleanup(lambda: outside.rmdir())
        job = JobState("outside", outside)
        job.status = "completed"
        self.service.jobs[job.job_id] = job
        with self.assertRaises(ValueError):
            self.service.delete_job(job.job_id)
        self.assertTrue(outside.is_dir())

    def test_memory_eviction_preserves_persisted_jobs_and_lazy_restore(self):
        for index in range(7):
            job = self.seed(f"cached-{index}")
            self.service.jobs.pop(job.job_id)
            with self.service.jobs_lock:
                self.service._cache_job_locked(job)
        self.assertEqual(len(self.service.jobs), 4)
        self.assertTrue((self.root / "cached-0/job_state.json").is_file())
        self.assertEqual(self.service.get_job("cached-0").status, "completed")
        self.assertLessEqual(len(self.service.jobs), 4)

    def test_local_http_rejects_hostile_origins_hosts_and_remote_mode_then_deletes_job(self):
        job = self.seed("http-job")
        server = create_server(port=0, service=self.service)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            for header in ({"Origin": "https://hostile.example"}, {"Host": "hostile.example"}):
                request = urllib.request.Request(base + "/api/delete-job", data=json.dumps({"job_id": job.job_id}).encode(),
                                                 headers={"Content-Type": "application/json", "X-CV-Engine-Token": self.service.browser_token, **header})
                with self.assertRaises(urllib.error.HTTPError) as error:
                    urllib.request.urlopen(request)
                self.assertEqual(error.exception.code, 403)
                self.assertTrue(job.job_dir.exists())
            request = urllib.request.Request(base + "/api/delete-job", data=json.dumps({"job_id": job.job_id}).encode(),
                                             headers={"Content-Type": "application/json", "X-CV-Engine-Token": self.service.browser_token})
            with urllib.request.urlopen(request) as response:
                self.assertEqual(json.load(response)["status"], "deleted")
            with self.assertRaises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(base + "/api/status?job_id=" + job.job_id)
            self.assertEqual(error.exception.code, 404)
            self.assertFalse(job.job_dir.exists())
        finally:
            server.shutdown()
            server.server_close()
            self.service.stop()
        self.service.config.access_mode = "remote"
        with self.assertRaises(ValueError):
            create_server(port=0, service=self.service)
