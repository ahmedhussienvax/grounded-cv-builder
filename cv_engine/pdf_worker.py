"""Credential-free subprocess entry point owning a separate Microsoft Word process."""

import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .pdf_backend import _conversion_environment, _word_executable
from .windows_process import process_identity, terminate_owned_word


class WordOperationError(RuntimeError):
    """Carry a bounded diagnostic stage without exposing document content or paths."""

    def __init__(self, stage: str, cause: Exception):
        super().__init__("Word conversion failed during " + stage)
        self.stage = stage
        self.error_type = type(cause).__name__
        self.error_code = getattr(cause, "hresult", None)
        attribute = str(cause).rsplit(".", 1)[-1] if isinstance(cause, AttributeError) else ""
        self.attribute = attribute if attribute.replace("_", "").isalnum() else ""
        reasons = {"Word process identity changed during startup.",
                   "Word process identity changed during automation binding.",
                   "Word automation object belongs to another process."}
        self.reason = str(cause) if str(cause) in reasons else ""


def _word_type_library(executable: str):
    import pythoncom
    import win32com.client.gencache
    library = pythoncom.LoadTypeLib(str(Path(executable).with_name("MSWORD.OLB")))
    guid, locale, _, major, minor, _ = library.GetLibAttr()
    return win32com.client.gencache.EnsureModule(str(guid), locale, major, minor, bForDemand=False)


def _launch_word(executable: str):
    startup = subprocess.STARTUPINFO()
    startup.dwFlags = subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = 0
    # /x creates a separate instance; /a and /m suppress global add-ins and startup macros.
    return subprocess.Popen([executable, "/x", "/a", "/m", "/q", "/w"],
                            env=_conversion_environment(), startupinfo=startup,
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _document_windows(pid: int) -> list[int]:
    import win32gui
    import win32process
    handles = []

    def child(hwnd, unused):
        if win32gui.GetClassName(hwnd) == "_WwG":
            handles.append(hwnd)

    def parent(hwnd, unused):
        if win32process.GetWindowThreadProcessId(hwnd)[1] == pid:
            win32gui.EnumChildWindows(hwnd, child, None)

    win32gui.EnumWindows(parent, None)
    return handles


def _application_from_window(hwnd: int, pid: int, interfaces):
    import pythoncom
    import win32con
    import win32gui
    import win32process
    reply = win32gui.SendMessageTimeout(hwnd, win32con.WM_GETOBJECT, 0, -16, win32con.SMTO_ABORTIFHUNG, 1000)
    reply = reply[-1] if isinstance(reply, tuple) else reply
    if not reply:
        return None
    native = pythoncom.ObjectFromLresult(reply, pythoncom.IID_IDispatch, 0)
    window = interfaces.Window(native)
    if win32process.GetWindowThreadProcessId(window.Hwnd)[1] != pid:
        raise RuntimeError("Word automation object belongs to another process.")
    return window.Application


def _word_application(identity: dict, interfaces):
    import pythoncom
    import win32gui
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        if process_identity(identity["pid"]) != identity:
            raise RuntimeError("Word process identity changed during startup.")
        try:
            for hwnd in _document_windows(identity["pid"]):
                application = _application_from_window(hwnd, identity["pid"], interfaces)
                if application is not None:
                    if process_identity(identity["pid"]) != identity:
                        raise RuntimeError("Word process identity changed during automation binding.")
                    return application
        except (pythoncom.com_error, win32gui.error):
            pass  # A Word frame may not expose automation until startup finishes.
        time.sleep(0.1)
    raise TimeoutError("The owned Word instance did not expose its automation window.")


def _close_private_word(application, identity: dict | None) -> None:
    import pythoncom
    if identity is None:
        return
    try:
        if application is not None and process_identity(identity["pid"]) == identity:
            application.Quit(SaveChanges=0)
    except pythoncom.com_error:
        pass  # Fingerprint-checked termination below recovers a blocked Quit call.
    finally:
        terminate_owned_word(identity)


def _word_rpc_call(operation):
    import pythoncom
    deadline = time.monotonic() + 15.0
    while True:
        try:
            return operation()
        except pythoncom.com_error as error:
            if error.hresult not in {-2147418111, -2147417846} or time.monotonic() >= deadline:
                raise
            pythoncom.PumpWaitingMessages()
            time.sleep(0.1)


@contextlib.contextmanager
def _private_word_application(identity_path: Path):
    import pythoncom
    pythoncom.CoInitialize()
    identity = application = None
    stage = "starting_word"
    try:
        worker_identity = process_identity(os.getpid())
        if worker_identity is None:
            raise RuntimeError("Conversion worker identity unavailable.")
        executable = _word_executable()
        if not executable:
            raise RuntimeError("Microsoft Word is not registered.")
        interfaces = _word_type_library(executable)
        process = _launch_word(executable)
        candidate = process_identity(process.pid)
        if not candidate or candidate["created"] <= worker_identity["created"] or Path(candidate["executable"]).name.casefold() != "winword.exe":
            raise RuntimeError("Word did not create a private conversion process.")
        identity = candidate
        identity_path.write_text(json.dumps(identity), encoding="utf-8")
        stage = "binding_word"
        application = _word_application(identity, interfaces)
        _word_rpc_call(lambda: setattr(application, "Visible", False))
        _word_rpc_call(lambda: setattr(application, "DisplayAlerts", 0))
        _word_rpc_call(lambda: setattr(application, "AutomationSecurity", 3))
        yield application
    except WordOperationError:
        raise
    except Exception as cause:
        raise WordOperationError(stage, cause) from cause
    finally:
        try:
            _close_private_word(application, identity)
        finally:
            application = None
            pythoncom.CoUninitialize()


def convert_with_private_word(source: Path, destination: Path, identity_path: Path) -> None:
    import pythoncom
    with _private_word_application(identity_path) as application:
        document = None
        stage = "opening_document"
        try:
            document = _word_rpc_call(lambda: application.Documents.Open(FileName=str(source), ReadOnly=True,
                                                                          AddToRecentFiles=False,
                                                                          ConfirmConversions=False, Visible=False))
            stage = "exporting_pdf"
            _word_rpc_call(lambda: document.SaveAs2(FileName=str(destination), FileFormat=17, AddToRecentFiles=False))
        except Exception as cause:
            raise WordOperationError(stage, cause) from cause
        finally:
            if document is not None:
                try:
                    document.Close(SaveChanges=0)
                except pythoncom.com_error:
                    pass  # The owned process is closed by the surrounding context.


def main() -> int:
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            convert_with_private_word(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
    except Exception as error:
        print(json.dumps({"error_type": getattr(error, "error_type", type(error).__name__),
                          "error_code": getattr(error, "error_code", getattr(error, "hresult", None)),
                          "stage": getattr(error, "stage", "starting_word"),
                          "attribute": getattr(error, "attribute", ""), "reason": getattr(error, "reason", "")}))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
