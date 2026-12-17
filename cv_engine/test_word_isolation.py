"""Word conversion binds only its recorded process and preserves unrelated sessions."""

import contextlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from .pdf_backend import PDFConversionError, run_conversion_process
from .pdf_worker import WordOperationError, convert_with_private_word


class WordCOMError(Exception):
    hresult = -2147352567


class WordBusyError(WordCOMError):
    hresult = -2147418111


class WordDocument:
    def __init__(self):
        self.closed = False
        self.export_error = None
        self.busy_exports = 0

    def SaveAs2(self, FileName, FileFormat, AddToRecentFiles):
        if self.busy_exports:
            self.busy_exports -= 1
            raise WordBusyError("Synthetic Word startup busy response")
        if self.export_error:
            raise self.export_error
        Path(FileName).write_bytes(b"%PDF-synthetic-external-Word-response")

    def Close(self, SaveChanges):
        self.closed = True


class WordApplication:
    def __init__(self):
        self.document = WordDocument()
        self.opened = False
        self.quit = False
        self.Documents = self

    def Open(self, **options):
        self.opened = True
        self.options = options
        return self.document

    def Quit(self, SaveChanges):
        self.quit = True


class TestPrivateWord(unittest.TestCase):
    def test_existing_word_process_is_not_exported_or_quit(self):
        for created in (50, 100):
            with self.subTest(created=created):
                with self.word_boundaries(created=created) as fixture:
                    with self.assertRaises(WordOperationError):
                        convert_with_private_word(fixture.source, fixture.destination, fixture.identity_path)
                    self.assertFalse(fixture.application.opened)
                    self.assertFalse(fixture.application.quit)
                    self.assertFalse(fixture.application.document.closed)
                    self.assertFalse(fixture.destination.exists())
                    self.assertFalse(fixture.identity_path.exists())
                    self.assertEqual(fixture.terminated, [])

    def test_owned_word_instance_exports_read_only_and_closes(self):
        with self.word_boundaries() as fixture:
            convert_with_private_word(fixture.source, fixture.destination, fixture.identity_path)
            self.assertTrue(fixture.destination.is_file())
            self.assertTrue(fixture.identity_path.is_file())
            self.assertTrue(fixture.application.options["ReadOnly"])
            self.assertFalse(fixture.application.options["AddToRecentFiles"])
            self.assertTrue(fixture.application.document.closed)
            self.assertTrue(fixture.application.quit)
            self.assertEqual(fixture.terminated, [fixture.word_identity])
            environment = fixture.launches[0][1]["env"]
            self.assertEqual(environment["USERPROFILE"], "C:\\Users\\Synthetic")
            self.assertNotIn("CUSTOM_API_KEY", environment)
            self.assertNotIn("OPENAI_API_KEY", environment)

    def test_foreign_automation_window_is_never_opened_or_quit(self):
        with self.word_boundaries(native_pid=77) as fixture:
            with self.assertRaises(WordOperationError) as failure:
                convert_with_private_word(fixture.source, fixture.destination, fixture.identity_path)
            self.assertEqual(failure.exception.stage, "binding_word")
            self.assertFalse(fixture.application.opened)
            self.assertFalse(fixture.application.quit)
            self.assertEqual(fixture.terminated, [fixture.word_identity])

    def test_export_failure_still_closes_and_reaps_owned_word(self):
        with self.word_boundaries() as fixture:
            fixture.application.document.export_error = WordCOMError("Synthetic export failure")
            with self.assertRaises(WordOperationError) as failure:
                convert_with_private_word(fixture.source, fixture.destination, fixture.identity_path)
            self.assertEqual(failure.exception.stage, "exporting_pdf")
            self.assertEqual(failure.exception.error_code, WordCOMError.hresult)
            self.assertTrue(fixture.application.document.closed)
            self.assertTrue(fixture.application.quit)
            self.assertEqual(fixture.terminated, [fixture.word_identity])

    def test_busy_word_export_recovers_without_reopening_the_document(self):
        with self.word_boundaries() as fixture:
            fixture.application.document.busy_exports = 1
            convert_with_private_word(fixture.source, fixture.destination, fixture.identity_path)
            self.assertTrue(fixture.destination.is_file())
            self.assertTrue(fixture.application.document.closed)
            self.assertTrue(fixture.application.quit)
            self.assertEqual(fixture.terminated, [fixture.word_identity])

    def test_identity_record_failure_reaps_word_before_document_access(self):
        with self.word_boundaries() as fixture:
            fixture.identity_path.mkdir()
            with self.assertRaises(WordOperationError):
                convert_with_private_word(fixture.source, fixture.destination, fixture.identity_path)
            self.assertFalse(fixture.application.opened)
            self.assertFalse(fixture.application.quit)
            self.assertEqual(fixture.terminated, [fixture.word_identity])

    @contextlib.contextmanager
    def word_boundaries(self, created=200, native_pid=99):
        # Only the Office/Windows SDK and process-launch boundaries are substituted.
        application = WordApplication()
        native = SimpleNamespace(Hwnd=25, Application=application)
        pythoncom = SimpleNamespace(CoInitialize=lambda: None, CoUninitialize=lambda: None,
                                    PumpWaitingMessages=lambda: None,
                                    IID_IDispatch="synthetic-interface", com_error=WordCOMError,
                                    ObjectFromLresult=lambda *args: native)
        win32process = SimpleNamespace(GetWindowThreadProcessId=lambda hwnd: (1, 99 if hwnd == 10 else native_pid))
        win32gui = SimpleNamespace(EnumWindows=lambda callback, argument: callback(10, argument),
                                   EnumChildWindows=lambda hwnd, callback, argument: callback(25, argument),
                                   GetClassName=lambda hwnd: "_WwG", SendMessageTimeout=lambda *args: (1, 25),
                                   error=WordCOMError)
        modules = {"pythoncom": pythoncom, "win32process": win32process, "win32gui": win32gui,
                   "win32con": SimpleNamespace(WM_GETOBJECT=61, SMTO_ABORTIFHUNG=2)}
        worker_identity = {"pid": os.getpid(), "created": 100, "executable": "/python.exe"}
        word_identity = {"pid": 99, "created": created, "executable": "/WINWORD.EXE"}
        terminated, launches = [], []

        def launch(command, **options):
            launches.append((command, options))
            return SimpleNamespace(pid=99)

        with tempfile.TemporaryDirectory() as directory, contextlib.ExitStack() as stack:
            stack.enter_context(patch.dict("sys.modules", modules))
            stack.enter_context(patch("cv_engine.pdf_worker._word_executable", return_value="/WINWORD.EXE"))
            stack.enter_context(patch("cv_engine.pdf_worker._word_type_library", return_value=SimpleNamespace(Window=lambda interface: interface)))
            stack.enter_context(patch("cv_engine.pdf_worker.process_identity", side_effect=lambda pid: worker_identity if pid == os.getpid() else word_identity))
            stack.enter_context(patch("cv_engine.pdf_worker.terminate_owned_word", side_effect=terminated.append))
            stack.enter_context(patch("cv_engine.pdf_worker.subprocess.Popen", side_effect=launch))
            stack.enter_context(patch("cv_engine.pdf_worker.subprocess.STARTUPINFO", side_effect=SimpleNamespace, create=True))
            stack.enter_context(patch("cv_engine.pdf_worker.subprocess.STARTF_USESHOWWINDOW", 1, create=True))
            stack.enter_context(patch.dict(os.environ, {"USERPROFILE":"C:\\Users\\Synthetic", "CUSTOM_API_KEY":"synthetic-secret", "OPENAI_API_KEY":"synthetic-secret"}))
            yield SimpleNamespace(application=application, source=Path(directory) / "input.docx",
                                  destination=Path(directory) / "input.pdf", identity_path=Path(directory) / "word.json",
                                  word_identity=word_identity, terminated=terminated, launches=launches)


class TestWordFailureEnvelope(unittest.TestCase):
    def test_converter_failure_reports_only_bounded_stage_and_hresult(self):
        secret = "synthetic-private-document-text"
        for stage in ("exporting_pdf", secret, []):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as directory:
                response = json.dumps({"stage":stage,"error_code":-2147352567,"error":secret}).encode()
                process = SimpleNamespace(returncode=1, communicate=lambda **kwargs: (response,b""), poll=lambda:1)
                with patch("cv_engine.pdf_backend.subprocess.Popen", return_value=process):
                    with self.assertRaises(PDFConversionError) as failure:
                        run_conversion_process(["synthetic-converter"], 1, Path(directory), Path(directory) / "word.json")
                self.assertNotIn(secret, str(failure.exception))
                if stage == "exporting_pdf":
                    self.assertIn("exporting_pdf", str(failure.exception))
                    self.assertIn("-2147352567", str(failure.exception))
