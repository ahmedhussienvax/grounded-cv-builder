"""Local dashboard identity and bounded readiness checks for launch/reuse."""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

APP_ID = "cv-engine"


class _LocalReadinessRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("Local readiness cannot redirect to another address.")


def dashboard_identity(jobs_dir: Path) -> dict[str, str]:
    project = Path(__file__).resolve().parent.parent
    locations = [os.path.normcase(str(path.resolve())) for path in (project, jobs_dir)]
    workspace_id = hashlib.sha256(json.dumps(locations).encode("utf-8")).hexdigest()
    return {"app_id": APP_ID, "workspace_id": workspace_id}


def dashboard_url(host: str, port: int) -> str:
    browser_host = "127.0.0.1" if host == "0.0.0.0" else host
    if ":" in browser_host:
        browser_host = f"[{browser_host}]"
    return f"http://{browser_host}:{port}"


def readiness_response(url: str) -> dict:
    # Loopback readiness must not traverse a configured system HTTP proxy.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _LocalReadinessRedirectHandler())
    with opener.open(url + "/ready", timeout=1) as response:
        payload = response.read(16385)
    if len(payload) > 16384:
        raise ValueError("Dashboard readiness response is too large.")
    readiness = json.loads(payload)
    if not isinstance(readiness, dict):
        raise ValueError("Dashboard readiness must be a JSON object.")
    return readiness


def matching_dashboard(url: str, identity: dict[str, str]) -> bool:
    try:
        readiness = readiness_response(url)
    except urllib.error.HTTPError as exc:
        exc.close()
        raise ValueError(f"Port is occupied or not ready at {url}. Choose --port with another port.") from exc
    except urllib.error.URLError:
        return False
    except (OSError, ValueError) as exc:
        raise ValueError(f"Port is occupied by an unrecognized service at {url}. Choose another --port.") from exc
    if any(readiness.get(key) != expected for key, expected in identity.items()):
        raise ValueError(f"Another app or CV Engine workspace is using {url}. Choose another --port.")
    if readiness.get("status") != "ready":
        raise ValueError(f"CV Engine at {url} is not ready. Wait for it to stop before restarting.")
    return True


def wait_for_dashboard(url: str, identity: dict[str, str]) -> None:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if matching_dashboard(url, identity):
            return
        time.sleep(.1)
    raise TimeoutError(f"CV Engine did not become ready at {url} within 10 seconds.")


def open_dashboard(url: str) -> None:
    import webbrowser

    try:
        opened = webbrowser.open(url)
    except (webbrowser.Error, OSError):
        opened = False
    if not opened:
        print(f"Browser could not be opened automatically. Open {url}")
