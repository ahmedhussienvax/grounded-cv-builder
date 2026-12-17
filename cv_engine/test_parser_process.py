"""Real child-process regressions for bounded native document ingestion."""

from __future__ import annotations

from contextlib import nullcontext
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from .budget import JobBudget
from .limits import IngestionLimits, ParserTimeoutError, validate_image_decode, validate_pdf_limits
from .parser_process import run_native_operation
from .parsers import _parse_docx_blocks, parse_old_cv_with_provenance
from .provenance import validate_record_integrity


def _write_pdf(path: Path) -> str:
    text = "Jane Doe managed seven staff and delivered reliable systems using documented procedures and careful reviews throughout the project."
    stream = f"BT /F1 12 Tf 40 740 Td ({text}) Tj ET".encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    contents = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, obj in enumerate(objects, 1):
        offsets.append(len(contents))
        contents.extend(f"{number} 0 obj\n".encode() + obj + b"\nendobj\n")
    xref = len(contents)
    contents.extend(f"xref\n0 {len(objects)+1}\n0000000000 65535 f \n".encode())
    for offset in offsets[1:]:
        contents.extend(f"{offset:010} 00000 n \n".encode())
    contents.extend(f"trailer\n<< /Size {len(objects)+1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    path.write_bytes(contents)
    return text


class TestNativeParserProcesses(unittest.TestCase):
    def test_real_pdf_and_docx_extraction_preserves_order_and_provenance(self):
        from docx import Document

        with tempfile.TemporaryDirectory(prefix="cv-parser-test-") as directory:
            root = Path(directory)
            pdf = root / "cv.pdf"
            expected = _write_pdf(pdf)
            text, records, warnings = parse_old_cv_with_provenance(pdf)
            self.assertEqual(text, expected)
            self.assertEqual(warnings, [])
            self.assertEqual(records[0].coordinates.page_number, 1)
            self.assertEqual(records[0].extraction_method, "native_text")
            for record in records:
                validate_record_integrity(record)

            document = Document()
            document.add_paragraph("Before table")
            table = document.add_table(rows=1, cols=1)
            cell = table.cell(0, 0)
            cell.text = "Before nested"
            nested = cell.add_table(rows=1, cols=1)
            nested.cell(0, 0).text = "Nested evidence"
            cell.add_paragraph("After nested")
            document.add_paragraph("After table")
            docx = root / "cv.docx"
            document.save(str(docx))
            text, records, warnings = parse_old_cv_with_provenance(docx)
            for earlier, later in zip(
                ["Before table", "Before nested", "Nested evidence", "After nested"],
                ["Before nested", "Nested evidence", "After nested", "After table"],
            ):
                self.assertLess(text.index(earlier), text.index(later))
            for record in records:
                validate_record_integrity(record)

    def test_actual_ingestion_boundaries_kill_blocked_native_children(self):
        real_popen = subprocess.Popen
        children = []

        def blocked_parser(_command, **kwargs):
            child = real_popen([sys.executable, "-c", "import time; time.sleep(30)"], **kwargs)
            children.append(child)
            return child

        with tempfile.TemporaryDirectory(prefix="cv-parser-test-") as directory:
            source = Path(directory) / "cv.docx"
            source.write_bytes(b"synthetic input; native library is the controlled process boundary")
            scenarios = [
                ("pdf_preflight", lambda: validate_pdf_limits(b"%PDF-synthetic", IngestionLimits(max_parse_time_s=0.15))),
                ("image_preflight", lambda: validate_image_decode(b"image", IngestionLimits(max_parse_time_s=0.15))),
                ("docx_extraction", lambda: _parse_docx_blocks(source)),
            ]
            for label, operation in scenarios:
                with self.subTest(operation=label), patch("cv_engine.limits.subprocess.Popen", side_effect=blocked_parser):
                    # A job deadline bounds DOCX extraction even when its configured
                    # native allowance is longer. Preflight has its own finite limit.
                    context = JobBudget(overall_timeout=0.15) if label == "docx_extraction" else nullcontext()
                    with context, self.assertRaises(ParserTimeoutError):
                        operation()
                    self.assertIsNotNone(children[-1].poll(), "Native child must actually stop")
                    self.assertIsNotNone(children[-1].returncode)

    def test_parser_process_does_not_inherit_provider_credentials_or_context(self):
        real_popen = subprocess.Popen
        child_program = (
            "import json,os,sys; request=json.load(sys.stdin); "
            "json.dump({'ok':True,'result':{'environment':dict(os.environ),"
            "'request':request}},sys.stdout)"
        )

        def inspected_parser(_command, **kwargs):
            return real_popen([sys.executable, "-c", child_program], **kwargs)

        with patch.dict(os.environ, {"OPENAI_API_KEY": "synthetic-private-key", "CUSTOM_API_KEY": "synthetic-private-key"}), \
             patch("cv_engine.limits.subprocess.Popen", side_effect=inspected_parser):
            result = run_native_operation("validate_pdf", b"%PDF-synthetic", IngestionLimits())
        self.assertNotIn("OPENAI_API_KEY", result["environment"])
        self.assertNotIn("CUSTOM_API_KEY", result["environment"])
        self.assertNotIn("synthetic-private-key", json.dumps(result))


if __name__ == "__main__":
    unittest.main()
