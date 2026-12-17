"""Process-owned storage bootstrap shared by the offline regression suites."""

from __future__ import annotations

import atexit
import os
from pathlib import Path
import sys
import tempfile
import socket
import ipaddress


_storage: tempfile.TemporaryDirectory | None = None
_original_jobs_dir = os.environ.get("CV_ENGINE_JOBS_DIR")
_services: list = []
_network_guard_installed = False


def _offline_network_guard() -> None:
    global _network_guard_installed
    if _network_guard_installed:
        return
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex
    original_lookup = socket.getaddrinfo

    def allowed(address) -> bool:
        if not isinstance(address, tuple):
            return True
        host, port = address[:2]
        if port == 11434:
            return False
        try:
            return host == "localhost" or ipaddress.ip_address(host).is_loopback
        except ValueError:
            return False

    def connect(connection, address):
        if not allowed(address):
            raise AssertionError("Tests must mock external/provider network calls.")
        return original_connect(connection, address)

    def connect_ex(connection, address):
        if not allowed(address):
            raise AssertionError("Tests must mock external/provider network calls.")
        return original_connect_ex(connection, address)

    def lookup(host, port, *args, **kwargs):
        if host is not None and not allowed((host, port)):
            raise AssertionError("Tests must mock external/provider DNS and network calls.")
        return original_lookup(host, port, *args, **kwargs)

    socket.socket.connect = connect
    socket.socket.connect_ex = connect_ex
    socket.getaddrinfo = lookup
    _network_guard_installed = True


def configure_test_storage() -> Path:
    """Select owned temporary storage even when operator configuration already exists.

    Importing the server before a test module is supported. An active service in
    another store is refused rather than stopped, restored, or repurposed.
    """
    global _storage
    loaded_server = sys.modules.get("cv_engine.server")
    existing = getattr(loaded_server, "_DEFAULT_SERVICE", None)
    owned_root = Path(_storage.name).resolve() if _storage is not None else None
    if existing is not None and existing.jobs_dir.resolve() != owned_root:
        admission = existing.admission
        if existing._started or admission._admitted_count:
            raise RuntimeError("Refusing to attach tests to an active service outside test-owned storage")

    if _storage is None:
        _storage = tempfile.TemporaryDirectory(prefix="cv_engine_owned_tests_", ignore_cleanup_errors=True)
    root = Path(_storage.name).resolve()
    os.environ["CV_ENGINE_JOBS_DIR"] = str(root)

    from . import server
    from .service import JobService

    existing = server._DEFAULT_SERVICE
    if existing is None or existing.jobs_dir.resolve() != root:
        if existing is not None:
            # An unstarted, idle service has no work or storage ownership to alter.
            existing.admission.shutdown()
        service = JobService(root, server.config.get_config())
        _services.append(service)
        server.set_service(service)
    server.JOBS_DIR = root
    server.JOB_EXECUTOR = None
    server.JOB_ADMISSION = None
    if not isinstance(server.JOBS, server._JobsProxy):
        server.JOBS = server._JobsProxy()
    _offline_network_guard()
    return root


def _cleanup_test_storage() -> None:
    for service in _services:
        try:
            service.stop()
        finally:
            service.admission.shutdown()
    if _original_jobs_dir is None:
        os.environ.pop("CV_ENGINE_JOBS_DIR", None)
    else:
        os.environ["CV_ENGINE_JOBS_DIR"] = _original_jobs_dir
    if _storage is not None:
        _storage.cleanup()


atexit.register(_cleanup_test_storage)
