"""Regressions for operator-configured storage and test import ordering."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


_IMPORT_PROBE = r'''
import importlib, json, os, sys
from pathlib import Path

sentinel = Path(os.environ["CV_ENGINE_JOBS_DIR"]).resolve()
before = {str(p.relative_to(sentinel)): p.read_bytes() for p in sentinel.rglob("*") if p.is_file()}
if sys.argv[1] == "preimported":
    from cv_engine import server
    server.get_service()
for module_name in sys.argv[2:]:
    importlib.import_module(module_name)
from cv_engine import server
from cv_engine.state import JobState
root = server.JOBS_DIR.resolve()
assert root != sentinel
assert Path(os.environ["CV_ENGINE_JOBS_DIR"]).resolve() == root
assert server.get_service().jobs_dir.resolve() == root
for module_name in sys.argv[2:]:
    module = sys.modules[module_name]
    if hasattr(module, "JOBS_DIR"):
        assert module.JOBS_DIR.resolve() == root
folder = root / "owned-synthetic-job"
job = JobState("owned-synthetic-job", folder)
job._persist()
server._restore_job_states()
assert "owned-synthetic-job" in server.get_service().jobs
assert "sentinel-customer-job" not in server.get_service().jobs
after = {str(p.relative_to(sentinel)): p.read_bytes() for p in sentinel.rglob("*") if p.is_file()}
assert before == after
print(json.dumps({"isolated": True, "sentinel_unchanged": True}))
'''


class TestOwnedStorageIsolation(unittest.TestCase):
    def test_configured_operator_store_is_ignored_in_each_import_order(self):
        variants = [
            (mode, modules)
            for mode in ("fresh", "preimported")
            for modules in (
                ("cv_engine.tests", "cv_engine.test_workflows"),
                ("cv_engine.test_workflows", "cv_engine.tests"),
            )
        ]
        for mode, modules in variants:
            with self.subTest(mode=mode, order=modules), tempfile.TemporaryDirectory() as td:
                sentinel = Path(td) / "operator-sentinel"
                customer = sentinel / "sentinel-customer-job"
                customer.mkdir(parents=True)
                state = {"job_id": customer.name, "status": "running", "state_revision": 1}
                (customer / "job_state.json").write_text(json.dumps(state), encoding="utf-8")
                (customer / "private.txt").write_text("Synthetic operator data", encoding="utf-8")
                env = {**os.environ, "CV_ENGINE_JOBS_DIR": str(sentinel)}
                result = subprocess.run(
                    [sys.executable, "-c", _IMPORT_PROBE, mode, *modules],
                    cwd=Path(__file__).resolve().parent.parent,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn('"sentinel_unchanged": true', result.stdout)
                self.assertEqual(json.loads((customer / "job_state.json").read_text()), state)

    def test_active_non_test_service_is_refused_without_stopping_it(self):
        probe = r'''
import importlib, os
from pathlib import Path
from cv_engine import server
service = server.get_service()
service.start(restore=False)
root = service.jobs_dir.resolve()
try:
    try:
        importlib.import_module("cv_engine.tests")
    except RuntimeError as exc:
        assert "active service outside test-owned storage" in str(exc)
    else:
        raise AssertionError("Tests repurposed an active operator service")
    assert service._started and service.storage_lock.is_held
    assert server.JOBS_DIR.resolve() == root
    assert Path(os.environ["CV_ENGINE_JOBS_DIR"]).resolve() == root
finally:
    service.stop()
'''
        with tempfile.TemporaryDirectory() as td:
            result = subprocess.run(
                [sys.executable, "-c", probe],
                cwd=Path(__file__).resolve().parent.parent,
                env={**os.environ, "CV_ENGINE_JOBS_DIR": td},
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
