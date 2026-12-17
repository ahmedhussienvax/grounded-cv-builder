"""Arabic, bilingual, document-fidelity and native conversion regression fixtures."""

import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from ._test_storage import configure_test_storage

configure_test_storage()

from .formatter import md_to_docx, visible_draft_text
from .intake import assess_inputs
from .pdf_backend import PDFConversionError, run_conversion_process
from .pipeline import JobState, run_pipeline
from .verifier import verify_cv


ARABIC_CV = """# أحمد حسن
ahmed@example.test | +٢٠١٠١٢٣٤٥٦٧٨
الملخص المهني
مهندس برمجيات يطور تطبيقات موثوقة ويدعم فريق العمل.
الخبرات المهنية
الشركة: شركة المثال | المسمى الوظيفي: مهندس برمجيات | الفترة: يناير ٢٠٢٠ - يناير ٢٠٢٤
- خفض وقت المعالجة بنسبة ١٠٪.
التعليم
بكالوريوس علوم الحاسب، جامعة المثال، ٢٠١٩
المهارات
Python، SQL
"""
ARABIC_JD = "مهندس برمجيات مطلوب مع خبرة في Python وSQL وتطوير التطبيقات. " * 12


class TestLanguagesAndDocuments(unittest.TestCase):
    def test_arabic_intake_and_verification_preserve_original_facts_and_block_metric_title_changes(self):
        intake = assess_inputs(ARABIC_CV, ARABIC_JD)
        self.assertTrue(intake.ready, intake.summary())
        self.assertTrue(verify_cv(ARABIC_CV, ARABIC_CV).passed)
        for changed in (ARABIC_CV.replace("١٠٪", "٩٠٪"), ARABIC_CV.replace("مهندس برمجيات", "مدير تقني", 2)):
            with self.subTest(changed=changed):
                self.assertFalse(verify_cv(changed, ARABIC_CV).passed)
        self.assertFalse(verify_cv(ARABIC_CV.replace("١٠٪", "-١٠٪"), ARABIC_CV).passed)

    def test_arabic_graduate_profile_does_not_require_corporate_history(self):
        graduate = "# مريم علي\nmariam@example.test\nالتعليم\nبكالوريوس هندسة، جامعة المثال\nالمهارات\nPython، SQL\nالمشاريع\n- طورت تطبيقاً لتنظيم مواعيد الدراسة باستخدام Python."
        intake = assess_inputs(graduate, ARABIC_JD)
        self.assertTrue(intake.ready, intake.summary())
        self.assertEqual(intake.profile_type, "student_graduate")
        self.assertTrue(verify_cv(graduate, graduate).passed)

    def test_arabic_pipeline_and_docx_keep_name_contact_links_and_rtl_properties(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            folder = Path(directory)
            (folder / "old_cv.txt").write_text(ARABIC_CV, encoding="utf-8")
            (folder / "job_description.txt").write_text(ARABIC_JD, encoding="utf-8")
            job = JobState("arabic", folder)
            options = {"provider": "ollama", "skip_research": True, "generate_pdf": False, "output_language": "ar", "direction": "rtl"}
            job.options = options
            with patch("cv_engine.rewriter._call_llm", side_effect=[ARABIC_CV, "# خطة\nتأكد من المتطلبات مع المرشح ثم حدد أهدافاً قابلة للقياس خلال ثلاثة أشهر."]):
                run_pipeline(job, options)
            self.assertEqual(job.status, "completed", job.error_message)
            from docx import Document
            document = Document(folder / "output" / "cv_tailored.docx")
            text = "\n".join(paragraph.text for paragraph in document.paragraphs)
            self.assertIn("أحمد حسن", text)
            self.assertIn("+٢٠١٠١٢٣٤٥٦٧٨", text)
            self.assertIn("<w:bidi", document.element.xml)
            self.assertTrue(any("mailto:" in relation.target_ref for relation in document.part.rels.values() if relation.is_external))

    def test_semantic_headers_lists_and_hyperlinks_preserve_approved_text(self):
        fixtures = (
            "# Jane Doe\njane@example.test\n## Experience\n### A very long employer heading for a technical delivery role\n- Built **reliable** services.\n## Education\nBachelor of Science",
            "Jane Doe\nEducation\nBachelor of Science\n---\nSkills\nPython\n1. First approved item\n2. Second approved item",
            "# Jane Doe\n[Portfolio](https://example.test/portfolio)\n## Skills\nPython and SQL",
        )
        from docx import Document
        with tempfile.TemporaryDirectory() as directory:
            for index, markdown in enumerate(fixtures):
                with self.subTest(index=index):
                    path = Path(directory) / f"fixture-{index}.docx"
                    md_to_docx(markdown, path)
                    document = Document(path)
                    actual = "\n".join(paragraph.text for paragraph in document.paragraphs if paragraph.text)
                    self.assertEqual(" ".join(actual.replace("\u200e", "").split()), " ".join(visible_draft_text(markdown).split()))
                    self.assertIn("Heading 1", {paragraph.style.name for paragraph in document.paragraphs})

    def test_conversion_timeout_terminates_owned_process_and_excludes_provider_credentials(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pid_file = root / "pid.txt"
            command = [sys.executable, "-c", "import os,time; from pathlib import Path; Path('pid.txt').write_text(str(os.getpid())); time.sleep(60)"]
            with self.assertRaises(PDFConversionError):
                run_conversion_process(command, .4, root)
            if pid_file.exists() and os.name != "nt":
                with self.assertRaises(ProcessLookupError):
                    os.kill(int(pid_file.read_text()), 0)
            command = [sys.executable, "-c", "import os; from pathlib import Path; Path('credential.txt').write_text(os.getenv('OPENAI_API_KEY','absent'))"]
            with patch.dict(os.environ, {"OPENAI_API_KEY": "private-test-key"}):
                run_conversion_process(command, 5, root)
            self.assertEqual((root / "credential.txt").read_text(), "absent")
