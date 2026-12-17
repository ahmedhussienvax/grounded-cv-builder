"""Synthetic user-visible regressions for factual review and independent roadmap delivery."""

import contextlib
import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from ._test_storage import configure_test_storage

configure_test_storage()

from .artifacts import get_artifact_file
from .ats import extract_jd_keywords, score_cv_against_jd
from .config import EngineConfig
from .pipeline import JobState, _load_job_source_records, run_pipeline
from .service import JobService
from .provenance import SourceRecord, SourceCoordinates, compute_content_hash, generate_record_id
from .review import read_review_history
from .verifier import verify_cv


GRADUATE = """# Maya Noor
maya@example.test | +201012345678
EDUCATION
Bachelor of Science, Example University, 2025
SKILLS
Python
PROJECTS
- Built a Python application for student scheduling and documented the complete installation workflow.
"""
OPTIONS = {"provider": "ollama", "skip_research": True, "generate_pdf": False}


class TestReviewAndAdvice(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name) / "job"
        self.folder.mkdir()
        (self.folder / "old_cv.txt").write_text(GRADUATE, encoding="utf-8")
        (self.folder / "job_description.txt").write_text("Python and SQL required for software development. " * 10, encoding="utf-8")
        self.job = JobState("job", self.folder)
        self.job.options = dict(OPTIONS)
        self.service = JobService(Path(self.temporary.name), EngineConfig(llm_provider="ollama"))
        self.service.jobs[self.job.job_id] = self.job
        self.addCleanup(self.service.admission.shutdown)

    def pipeline(self, replies):
        with contextlib.redirect_stdout(io.StringIO()), patch("cv_engine.rewriter._call_llm", side_effect=replies):
            return run_pipeline(self.job, self.job.options)

    def test_roadmap_failure_retains_verified_cv_and_retry_publishes_new_revision(self):
        self.pipeline([GRADUATE, RuntimeError("provider offline")])
        self.assertEqual(self.job.status, "partial_success")
        self.assertTrue(self.job.verification_passed)
        old_revision = self.job.artifact_revision
        self.assertTrue(get_artifact_file(self.folder / "output", "cv_tailored.docx")[2])
        self.assertFalse(get_artifact_file(self.folder / "output", "gap_analysis.md")[2])
        with contextlib.redirect_stdout(io.StringIO()), patch("cv_engine.rewriter._call_llm", return_value="# Roadmap\nConfirm SQL knowledge with the client before choosing a learning milestone."):
            self.service.retry_roadmap(self.job, old_revision)
            deadline = time.monotonic() + 5
            while self.job.status == "generating_roadmap" and time.monotonic() < deadline:
                time.sleep(.01)
        self.assertEqual(self.job.status, "completed")
        self.assertGreater(self.job.artifact_revision, old_revision)
        self.assertTrue(get_artifact_file(self.folder / "output", "gap_analysis.md")[2])
        self.assertTrue(get_artifact_file(self.folder / "output", "cv_tailored.docx", old_revision)[2])

    def test_blocked_draft_cannot_supply_roadmap_strengths(self):
        self.pipeline([GRADUATE.replace("Python\n", "Python, SQL\n")])
        self.assertEqual(self.job.status, "blocked_hallucination")
        self.assertEqual(self.job.gap_analysis, "")
        self.assertFalse(get_artifact_file(self.folder / "output", "gap_analysis.md")[2])

    def test_client_evidence_resolves_claim_without_mutating_original_and_stale_review_is_rejected(self):
        draft = GRADUATE.replace("Python\n", "Python, SQL\n")
        self.pipeline([draft])
        originals = (self.folder / "source_records.json").read_bytes()
        candidate = next(record for record in _load_job_source_records(self.folder) if record.source_role == "candidate_material")
        claim_index = next(index for index, claim in enumerate(self.job.claims) if claim["value"] == "SQL")
        request = {
            "action": "evidence", "expected_revision": self.job.artifact_revision,
            "expected_source_revision": self.job.source_revision, "parent_record_id": candidate.record_id,
            "text": "Skills: SQL", "author": "Synthetic reviewer", "confirmation_method": "client_confirmed",
            "claim_index": claim_index,
        }
        with contextlib.redirect_stdout(io.StringIO()):
            response, status = self.service.review_job(self.job, draft, request)
        self.assertEqual(status, 200, response)
        self.assertTrue(self.job.verification_passed)
        self.assertEqual((self.folder / "source_records.json").read_bytes(), originals)
        self.assertEqual((self.folder / "old_cv.txt").read_text(encoding="utf-8"), GRADUATE)
        history = read_review_history(self.folder)
        self.assertEqual(history[0]["confirmation_method"], "client_confirmed")
        self.assertEqual(history[0]["claim"]["value"], "SQL")
        self.assertTrue(verify_cv(draft, _load_job_source_records(self.folder)).passed)
        response, status = self.service.review_job(self.job, draft, request)
        self.assertEqual(status, 409)
        self.assertEqual(response["code"], "REVISION_CONFLICT")

    def test_job_requirements_cannot_be_promoted_to_confirmed_candidate_evidence(self):
        self.pipeline([GRADUATE, "# Roadmap\nConfirm requirements."])
        jd = next(record for record in _load_job_source_records(self.folder) if record.source_role == "jd")
        request = {"action": "evidence", "expected_revision": self.job.artifact_revision,
                   "expected_source_revision": self.job.source_revision, "parent_record_id": jd.record_id,
                   "text": "Skills: SQL", "confirmation_method": "client_confirmed"}
        response, status = self.service.review_job(self.job, GRADUATE, request)
        self.assertEqual(status, 400, response)
        self.assertFalse((self.folder / "evidence_reviews.json").exists())
        self.assertTrue(self.job.verification_passed)

    def test_unresolved_claim_remains_blocked_until_a_specific_correction(self):
        self.pipeline([GRADUATE, "# Roadmap\nConfirm requirements."])
        claim_index = next(index for index, claim in enumerate(self.job.claims) if claim["value"] == "Python")
        request = {"action": "unresolved", "expected_revision": self.job.artifact_revision,
                   "expected_source_revision": self.job.source_revision, "claim_index": claim_index}
        with contextlib.redirect_stdout(io.StringIO()):
            _, status = self.service.review_job(self.job, GRADUATE, request)
            self.assertEqual(status, 409)
            self.assertFalse(self.job.verification_passed)
            _, status = self.service.reformat_job(self.job, GRADUATE)
            self.assertEqual(status, 409)
        self.assertFalse(get_artifact_file(self.folder / "output", "cv_tailored.docx")[2])

    def test_ocr_correction_preserves_original_and_expires_after_base_source_changes(self):
        extracted = GRADUATE.replace("Python", "Pyhton")
        coordinates = SourceCoordinates(page_number=1, line_start=1)
        record = SourceRecord(generate_record_id("scan.pdf", "candidate_material", coordinates, extracted),
                              "candidate_material", "scan.pdf", compute_content_hash(extracted), extracted, "ocr", coordinates)
        path = self.folder / "source_records.json"
        original = json.dumps([record.to_dict()])
        path.write_text(original, encoding="utf-8")
        self.job.profile_type = "student_graduate"
        with contextlib.redirect_stdout(io.StringIO()):
            self.service.reformat_job(self.job, GRADUATE)
            request = {"action": "ocr", "expected_revision": self.job.artifact_revision,
                       "expected_source_revision": self.job.source_revision, "parent_record_id": record.record_id,
                       "text": GRADUATE, "confirmation_method": "checked_original", "author": "Synthetic reviewer"}
            response, status = self.service.review_job(self.job, GRADUATE, request)
        self.assertEqual(status, 200, response)
        self.assertEqual(path.read_text(encoding="utf-8"), original)
        self.assertTrue(verify_cv(GRADUATE, _load_job_source_records(self.folder)).passed)
        altered = extracted + "\nUnrelated new source note."
        changed = SourceRecord(generate_record_id("scan.pdf", "candidate_material", coordinates, altered),
                               "candidate_material", "scan.pdf", compute_content_hash(altered), altered, "ocr", coordinates)
        path.write_text(json.dumps([changed.to_dict()]), encoding="utf-8")
        self.assertFalse(verify_cv(GRADUATE, _load_job_source_records(self.folder)).passed)


class TestExplainableCoverage(unittest.TestCase):
    def test_negated_percentage_cannot_be_released_as_an_achievement(self):
        self.assertFalse(verify_cv("- Reduced costs by 10%.", "- Never reduced costs by 10%.").passed)
        self.assertTrue(verify_cv("- Reduced costs by 10%.", "- No outages; reduced costs by 10%.").passed)

    def test_synonyms_count_once_and_report_original_required_preferred_spans(self):
        vocabulary = extract_jd_keywords("Kubernetes (K8s) is required. Machine learning (ML) preferred.")
        report = score_cv_against_jd("Skills: K8s, machine learning", vocabulary)
        self.assertEqual(report.jd_keywords, ["kubernetes", "machine learning"])
        self.assertEqual(report.to_dict()["denominator"], 2)
        self.assertEqual(report.match_score_pct, 100)
        self.assertEqual({entry["importance"] for entry in report.explanations}, {"required", "preferred"})
        self.assertIn("Kubernetes (K8s)", report.explanations[0]["jd_span"])

    def test_negated_skills_ambiguous_aliases_and_unknown_domains_are_not_positive_coverage(self):
        report = score_cv_against_jd("No experience with Python. Proficient in SQL.", extract_jd_keywords("Python and SQL required."))
        self.assertEqual(report.cv_matched, ["sql"])
        self.assertEqual(next(entry for entry in report.explanations if entry["term"] == "python")["gap_kind"], "confirmed_missing")
        for text in ("Dr. Smith keeps the warehouse safe in BC.", "py bc dr safe", "Kind and enthusiastic person."):
            with self.subTest(text=text):
                self.assertEqual(extract_jd_keywords(text), [])
        self.assertEqual(score_cv_against_jd("Example", []).to_dict()["status"], "insufficient_terms")

    def test_domain_taxonomies_preserve_real_multiword_requirements(self):
        for jd, expected in (("Accounts payable and bank reconciliation required.", "bank reconciliation"),
                             ("Patient care and infection control required.", "infection control"),
                             ("Welding and electrical installation required.", "electrical installation"),
                             ("Customer service and scheduling preferred.", "customer service")):
            with self.subTest(jd=jd):
                self.assertIn(expected, extract_jd_keywords(jd))
