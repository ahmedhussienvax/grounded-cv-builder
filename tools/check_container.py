"""Isolated non-root container, local proxy and synthetic backup/restore smoke checks."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import time
import uuid
import io
import tarfile


def docker(*arguments):
    completed = subprocess.run(["docker", *arguments], capture_output=True, text=True)
    if completed.returncode:
        raise RuntimeError(completed.stderr.strip())
    return completed.stdout.strip()


def python_in(container, source):
    return docker("exec", container, "python", "-c", source)


def ready(container, port=5000):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        try:
            return python_in(container, f"import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:{port}/ready',timeout=2).status)") == "200"
        except RuntimeError:
            time.sleep(.5)
    raise AssertionError("Container did not become ready")


SEED = r'''
from pathlib import Path
import json, urllib.request
from unittest.mock import patch
from cv_engine.pipeline import JobState,run_pipeline
root=Path('/data/jobs')
source="""# Example Candidate
example@example.test
EDUCATION
Bachelor of Science, Example University
SKILLS
Python
PROJECTS
- Built a Python application and documented installation, testing and support procedures for the team.
"""
for identity,cv in [('completed-smoke',source),('waiting-smoke','Unstructured synthetic notes')]:
    folder=root/identity
    folder.mkdir()
    (folder/'old_cv.txt').write_text(cv,encoding='utf-8')
    (folder/'job_description.txt').write_text('Python required for software development. '*20,encoding='utf-8')
    job=JobState(identity,folder)
    job.options={'provider':'ollama','skip_research':True,'generate_pdf':False}
    with patch('cv_engine.rewriter._call_llm',return_value=source):
        run_pipeline(job,job.options)
    assert job.status == ('completed' if identity=='completed-smoke' else 'needs_info'),job.error_message
print('seeded')
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default="cv-engine:local-20261106")
    parser.add_argument("--proxy-image", default="nginx:1.28-alpine")
    arguments = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    qa = root / ".qa"
    qa.mkdir(exist_ok=True)
    token = uuid.uuid4().hex[:10]
    first, restored, proxy, prepare = ["cv-engine-qa-" + token + suffix for suffix in ("-first", "-restored", "-proxy", "-prepare")]
    volume = "cv-engine-qa-" + token + "-restore"
    owned = []
    with tempfile.TemporaryDirectory(prefix="container-check-", dir=qa) as directory:
        backup = Path(directory) / "backup"
        backup.mkdir()
        try:
            docker("run", "-d", "--name", first, "--network", "none", "--read-only", "--cap-drop", "ALL",
                   "--security-opt", "no-new-privileges:true", "--memory", "1g", "--pids-limit", "256",
                   "--tmpfs", "/tmp:rw,size=256m", "--tmpfs", "/data/jobs:rw,uid=10001,gid=10001,mode=700", arguments.image)
            owned.append(first)
            assert ready(first)
            assert docker("exec", first, "id", "-u") == "10001"
            python_in(first, "import os; assert not os.access('/app',os.W_OK); assert os.access('/data/jobs',os.W_OK)")
            python_in(first, SEED)
            python_in(first, "import json,urllib.request; reply=json.load(urllib.request.urlopen('http://127.0.0.1:5000/api/results?job_id=completed-smoke')); assert reply['deliverables_available']")
            config = root / "deploy" / "nginx.conf"
            docker("run", "-d", "--name", proxy, "--network", "container:" + first,
                   "--mount", f"type=bind,source={config},target=/etc/nginx/conf.d/default.conf,readonly", arguments.proxy_image)
            owned.append(proxy)
            docker("exec", proxy, "nginx", "-t")
            assert ready(first, 8080)
            archive = subprocess.run(["docker", "exec", first, "tar", "-C", "/data/jobs", "-cf", "-", "."], check=True, capture_output=True).stdout
            (backup / "synthetic-backup.tar").write_bytes(archive)
            print("Synthetic backup entries:", tarfile.open(fileobj=io.BytesIO(archive)).getnames()[:5], flush=True)
            docker("stop", "--time", "10", proxy)
            docker("stop", "--time", "20", first)
            docker("volume", "create", volume)
            owned.append(prepare)
            docker("run", "-d", "--name", prepare, "--network", "none", "--mount", f"type=volume,source={volume},target=/data/jobs",
                   "--entrypoint", "sleep", arguments.image, "120")
            extraction = """import sys,tarfile
archive=tarfile.open(fileobj=sys.stdin.buffer,mode='r|*')
for member in archive:
    if member.name == 'jobs':
        continue
    if member.name.startswith('jobs/'):
        member.name=member.name[5:]
    archive.extract(member,'/data/jobs',filter='data')
"""
            subprocess.run(["docker", "exec", "-i", prepare, "python", "-c", extraction], input=archive, check=True, capture_output=True)
            docker("stop", "--time", "5", prepare)
            owned.append(restored)
            docker("run", "-d", "--name", restored, "--network", "none", "--read-only", "--tmpfs", "/tmp:rw,size=256m",
                   "--mount", f"type=volume,source={volume},target=/data/jobs", arguments.image)
            assert ready(restored)
            print(python_in(restored, "from pathlib import Path; print([str(p) for p in Path('/data/jobs').rglob('job_state.json')])"), flush=True)
            python_in(restored, "import json,urllib.request; b='http://127.0.0.1:5000'; assert json.load(urllib.request.urlopen(b+'/api/status?job_id=waiting-smoke'))['status']=='needs_info'; assert json.load(urllib.request.urlopen(b+'/api/results?job_id=completed-smoke'))['deliverables_available']; assert urllib.request.urlopen(b+'/api/download?job_id=completed-smoke&file=cv_tailored.docx').read(2)==b'PK'")
            docker("stop", "--time", "20", restored)
            result = {"non_root": True, "read_only_root": True, "local_proxy": True, "backup_restore": True, "graceful_stop": True}
            (qa / "container-report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(json.dumps(result))
        finally:
            for container in reversed(owned):
                if not container.startswith("cv-engine-qa-" + token):
                    raise AssertionError("Refusing cleanup of an unowned container")
                subprocess.run(["docker", "rm", "-f", container], capture_output=True, check=False)
            if volume.startswith("cv-engine-qa-" + token):
                subprocess.run(["docker", "volume", "rm", volume], capture_output=True, check=False)


if __name__ == "__main__":
    main()
