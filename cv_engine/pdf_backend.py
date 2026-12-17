"""Optional PDF backends with owned profiles, process deadlines and bounded conversion."""

from __future__ import annotations

import importlib.util
import json
import os
import re
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

from .budget import get_job_budget
from .windows_process import terminate_owned_word

_CONVERSION_SLOT = threading.BoundedSemaphore(1)


class PDFConversionError(Exception):
    """Conversion failed while the verified DOCX remains usable."""


class PDFDependencyMissingError(PDFConversionError):
    """No selected conversion backend is installed."""


def libreoffice_binary() -> str | None:
    discovered = shutil.which("soffice") or shutil.which("libreoffice")
    if discovered:
        return discovered
    for base in (os.environ.get("PROGRAMFILES", ""), os.environ.get("PROGRAMFILES(X86)", "")):
        candidate = Path(base) / "LibreOffice" / "program" / "soffice.exe"
        if base and candidate.is_file():
            return str(candidate)
    return None


def _word_executable() -> str | None:
    if sys.platform != "win32":
        return None
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, r"Word.Application\CLSID") as key:
            clsid = winreg.QueryValue(key, None)
        with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, "CLSID\\" + clsid + r"\LocalServer32") as key:
            command = winreg.QueryValue(key, None)
        match = re.match(r'\s*"?(.+?\.exe)', command, re.I)
        if match:
            executable = Path(match.group(1))
            if executable.name.casefold() == "winword.exe" and executable.is_file():
                return str(executable)
    except OSError:
        return None
    return None


def _word_available() -> bool:
    return bool(sys.platform == "win32" and importlib.util.find_spec("docx2pdf") and _word_executable())


def pdf_capabilities(backend: str = "auto") -> dict:
    if backend == "disabled":
        return {"status": "disabled", "backend": None, "available": False}
    if backend in {"auto", "libreoffice"} and libreoffice_binary():
        return {"status": "available", "backend": "libreoffice", "available": True}
    if backend == "word" and _word_available():
        return {"status": "available", "backend": "word", "available": True}
    return {"status": "unavailable", "backend": None, "available": False,
            "reason": "Install LibreOffice for automatic PDF conversion, or explicitly select the Word backend with docx2pdf and Microsoft Word. DOCX remains available."}


def _conversion_environment() -> dict[str, str]:
    allowed = {"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "APPDATA", "LOCALAPPDATA", "LANG", "LC_ALL",
               "USERPROFILE", "USERNAME", "USERDOMAIN", "HOMEDRIVE", "HOMEPATH", "PROGRAMDATA", "PROGRAMFILES",
               "PROGRAMFILES(X86)", "PROGRAMW6432", "COMMONPROGRAMFILES", "COMMONPROGRAMFILES(X86)", "COMSPEC"}
    return {key: val for key, val in os.environ.items() if key.upper() in allowed}


def _word_failure_details(stdout: bytes) -> str:
    try:
        failure = json.loads(stdout)
    except (ValueError, UnicodeDecodeError):
        return ""
    if not isinstance(failure, dict):
        return ""
    stage = failure.get("stage")
    if not isinstance(stage, str) or stage not in {"starting_word", "binding_word", "opening_document", "exporting_pdf"}:
        return ""
    details = " Stage: " + stage + "."
    if type(failure.get("error_code")) is int:
        details += " HRESULT: " + str(failure["error_code"]) + "."
    return details


def _terminate_conversion(process) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=5, creationflags=subprocess.CREATE_NO_WINDOW)
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if process.poll() is None:
        process.kill()


def run_conversion_process(command: list[str], timeout_s: float, directory: Path, word_identity_path: Path | None = None) -> None:
    options = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    try:
        process = subprocess.Popen(command, cwd=directory, env=_conversion_environment(),
                                   stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **options)
    except OSError as exc:
        raise PDFDependencyMissingError("Selected PDF converter could not start.") from exc
    try:
        stdout, _ = process.communicate(timeout=timeout_s)
        if process.returncode:
            details = _word_failure_details(stdout) if word_identity_path is not None else ""
            raise PDFConversionError("PDF converter exited without completing the document." + details)
    except subprocess.TimeoutExpired as exc:
        _terminate_conversion(process)
        process.communicate(timeout=5)
        raise PDFConversionError("PDF conversion exceeded its deadline and was terminated.") from exc
    except BaseException:
        _terminate_conversion(process)
        process.communicate(timeout=5)
        raise
    finally:
        if word_identity_path and word_identity_path.is_file():
            try:
                identity = json.loads(word_identity_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                identity = None
            if isinstance(identity, dict):
                terminate_owned_word(identity)


def convert_docx_to_pdf(docx_path: Path, cfg) -> Path:
    docx_path = docx_path.resolve()
    capability = pdf_capabilities(cfg.pdf_backend)
    if not capability["available"]:
        raise PDFDependencyMissingError(capability.get("reason", "PDF conversion is disabled."))
    budget = get_job_budget()
    allowance = min(cfg.pdf_timeout_s, budget.remaining_time()) if budget else cfg.pdf_timeout_s
    deadline = time.monotonic() + allowance
    if allowance <= 0 or not _CONVERSION_SLOT.acquire(timeout=allowance):
        raise PDFConversionError("PDF conversion could not obtain capacity within its deadline.")
    try:
        with tempfile.TemporaryDirectory(prefix=".cv-engine-pdf-", dir=docx_path.parent) as directory:
            temporary = Path(directory)
            staged = temporary / "input.docx"
            shutil.copy2(docx_path, staged)
            if capability["backend"] == "libreoffice":
                identity_path = None
                profile = (temporary / "profile").as_uri()
                command = [libreoffice_binary(), f"-env:UserInstallation={profile}", "--headless", "--norestore", "--nodefault",
                           "--convert-to", "pdf:writer_pdf_Export", "--outdir", str(temporary), str(staged)]
            else:
                identity_path = temporary / "word-process.json"
                command = [sys.executable, "-m", "cv_engine.pdf_worker", str(staged), str(temporary / "input.pdf"), str(identity_path)]
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise PDFConversionError("PDF conversion deadline expired before launch.")
            run_conversion_process(command, remaining, Path(__file__).resolve().parent.parent, identity_path)
            generated = temporary / "input.pdf"
            if time.monotonic() >= deadline or not generated.is_file() or generated.stat().st_size < 100:
                raise PDFConversionError("PDF converter did not produce a complete file within its deadline.")
            with generated.open("rb") as stream:
                if stream.read(5) != b"%PDF-":
                    raise PDFConversionError("Converter output is not a PDF.")
            destination = docx_path.with_suffix(".pdf")
            shutil.copy2(generated, destination)
            return destination
    finally:
        _CONVERSION_SLOT.release()
