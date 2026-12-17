"""Release review regressions for factual holds and named source identity."""

import contextlib
from dataclasses import asdict
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ._test_storage import configure_test_storage

configure_test_storage()

from .config import EngineConfig
from .pipeline import JobState, run_pipeline, _load_job_source_records
from .service import JobService
from .provenance import SourceRecord, SourceCoordinates, compute_content_hash, compute_source_revision, deserialize_records, generate_record_id, ProvenanceIntegrityError
from .review import reviewed_source_records
from .review import enforce_review_holds
from .verifier import verify_cv

SOURCE = """# Avery Example
avery@example.test
EDUCATION
Bachelor of Science, Example University
SKILLS
Python
PROJECTS
- Built a Python application and documented installation, testing and support for the project team.
"""


class TestReviewedFactualHolds(unittest.TestCase):
    def test_title_label_before_organization_cannot_evade_hold(self):
        source = "PROFESSIONAL EXPERIENCE\nENGINEER\nOrganization: Alpha Ltd | Period: 2020 - 2021\n- Built customer applications."
        record = SourceRecord(generate_record_id("source.txt", "candidate_material", None, source), "candidate_material", "source.txt", compute_content_hash(source), source, "native_text")
        held = next(claim for claim in verify_cv(source, [record]).claims if claim.category == "experience")
        draft = source.replace("ENGINEER", "Title: Eng")
        report = verify_cv(draft, [record])
        self.assertTrue(report.passed)
        enforce_review_holds(report, [{"action": "unresolved", "claim": asdict(held)}], [record])
        self.assertFalse(report.passed)

    def test_equivalent_role_spellings_preserve_an_unresolved_hold(self):
        source = "PROFESSIONAL EXPERIENCE\nOrganization: Alpha Ltd\nTitle: ENGINEER\nPeriod: 2020-2021\n- Built customer applications."
        record = SourceRecord(generate_record_id("source.txt", "candidate_material", None, source), "candidate_material", "source.txt", compute_content_hash(source), source, "native_text")
        original = verify_cv(source, [record])
        held = next(claim for claim in original.claims if claim.category == "experience")
        history = [{"action": "unresolved", "claim": asdict(held)}]
        for draft in (source.replace("Alpha Ltd", "Alpha"), source.replace("ENGINEER", "Eng")):
            with self.subTest(draft=draft):
                report = verify_cv(draft, [record])
                self.assertTrue(report.passed)
                enforce_review_holds(report, history, [record])
                self.assertFalse(report.passed)

    def test_legacy_confirmation_resolves_only_its_confirmed_role(self):
        source = "PROFESSIONAL EXPERIENCE\nOrganization: Alpha Ltd | Title: Engineer | Period: 2020-2021\n- Built customer applications.\nOrganization: Beta Ltd | Title: Engineer | Period: 2022-2023\n- Built customer applications."
        record = SourceRecord(generate_record_id("source.txt", "candidate_material", None, source), "candidate_material", "source.txt", compute_content_hash(source), source, "native_text")
        report = verify_cv(source, [record])
        held = next(claim for claim in report.claims if claim.category == "experience" and claim.claim_context["organization"] == "Alpha Ltd")
        legacy = asdict(held)
        legacy.pop("claim_context")
        from .provenance import create_correction_record
        text = "Organization: Alpha Ltd | Title: Engineer | Period: 2020-2021\n- Built customer applications."
        correction = create_correction_record(record, text, notes="client_confirmed")
        history = [{"action": "unresolved", "claim": legacy}, {"action": "evidence", "claim": asdict(held), "record": correction.to_dict()}]
        enforce_review_holds(report, history, [record, correction])
        self.assertTrue(all(claim.verified for claim in report.claims if claim.category == "experience" and claim.claim_context["organization"] == "Alpha Ltd"))
        self.assertTrue(any(not claim.verified for claim in report.claims if claim.category == "experience" and claim.claim_context["organization"] == "Beta Ltd"))

    def test_equal_metrics_in_other_roles_do_not_clear_a_held_fact(self):
        context = "PROFESSIONAL EXPERIENCE\nOrganization: Alpha Works | Title: Data Analyst | Period: 2020-2022\n- Reduced costs by 10%.\nOrganization: Beta Works | Title: Data Analyst | Period: 2022-2024\n- Reduced costs by 10%."
        record = SourceRecord(generate_record_id("source.txt", "candidate_material", None, context), "candidate_material", "source.txt", compute_content_hash(context), context, "native_text")
        report = verify_cv(context, [record])
        self.assertTrue(report.passed)
        metric = next(claim for claim in report.claims if claim.category == "metric" and claim.claim_context["organization"] == "Alpha Works")
        held = {"category": metric.category, "value": metric.value, "claim_context": metric.claim_context}
        other_text = "Organization: Beta Works | Title: Data Analyst | Period: 2022-2024\n- Reduced costs by 10%."
        from .provenance import create_correction_record
        correction = create_correction_record(record, other_text, notes="client_confirmed")
        history = [{"action": "unresolved", "claim": held}, {"action": "evidence", "claim": held, "record": correction.to_dict()}]
        enforce_review_holds(report, history, [record, correction])
        self.assertFalse(report.passed)
        self.assertTrue(any(not claim.verified and claim.claim_context["organization"] == "Alpha Works" for claim in report.claims if claim.category == "metric"))
        self.assertTrue(all(claim.verified for claim in report.claims if claim.category == "metric" and claim.claim_context["organization"] == "Beta Works"))

    def test_unrelated_evidence_cannot_clear_hold_but_specific_confirmation_can(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            folder = root / "job"
            folder.mkdir()
            (folder / "old_cv.txt").write_text(SOURCE, encoding="utf-8")
            (folder / "job_description.txt").write_text("Python required. " * 30, encoding="utf-8")
            job = JobState("job", folder)
            job.options = {"provider": "ollama", "skip_research": True, "generate_pdf": False}
            service = JobService(root, EngineConfig(llm_provider="ollama"))
            service.jobs[job.job_id] = job
            try:
                with patch("cv_engine.rewriter._call_llm", return_value=SOURCE):
                    run_pipeline(job, job.options)
                index = next(index for index, claim in enumerate(job.claims) if claim["category"] == "skill" and claim["value"] == "Python")
                unresolved = {"action": "unresolved", "expected_revision": job.artifact_revision,
                              "expected_source_revision": job.source_revision, "claim_index": index}
                self.assertEqual(service.review_job(job, SOURCE, unresolved)[1], 409)
                parent = next(record for record in _load_job_source_records(folder) if record.source_role == "candidate_material")
                unrelated = {"action": "evidence", "expected_revision": job.artifact_revision,
                             "expected_source_revision": job.source_revision, "claim_index": index,
                             "parent_record_id": parent.record_id, "text": "Skills: SQL", "confirmation_method": "client_confirmed"}
                self.assertEqual(service.review_job(job, SOURCE, unrelated)[1], 409)
                self.assertFalse(job.verification_passed)
                confirmed = {**unrelated, "expected_revision": job.artifact_revision,
                             "expected_source_revision": job.source_revision, "text": "Skills: Python"}
                self.assertEqual(service.review_job(job, SOURCE, confirmed)[1], 200)
                self.assertTrue(job.verification_passed)
            finally:
                service.admission.shutdown()


class TestNamedSourceIdentity(unittest.TestCase):
    def record(self, heading, identity=None):
        coordinates = SourceCoordinates(section_heading=heading)
        text = "N/A"
        return SourceRecord(identity or generate_record_id("questionnaire_answers.txt", "questionnaire_fact", coordinates, text),
                            "questionnaire_fact", "questionnaire_answers.txt", compute_content_hash(text), text, "structured_answer", coordinates)

    def test_equal_answers_in_different_fields_retain_distinct_provenance(self):
        records = [self.record("Education"), self.record("Location")]
        self.assertNotEqual(records[0].record_id, records[1].record_id)
        self.assertEqual(len(reviewed_source_records(records, [])), 2)
        self.assertNotEqual(compute_source_revision(records), compute_source_revision([self.record("Skills"), records[1]]))

    def test_legacy_conflicting_field_ids_fail_closed_without_losing_one(self):
        identity = "src-" + compute_content_hash("questionnaire_answers.txt|questionnaire_fact|p0|b0|l0|N/A")[:12]
        records = [self.record("Education", identity), self.record("Location", identity)]
        self.assertEqual(len(deserialize_records([records[0].to_dict()])), 1)
        with self.assertRaises(ProvenanceIntegrityError):
            deserialize_records([record.to_dict() for record in records])
        with self.assertRaises(ProvenanceIntegrityError):
            reviewed_source_records(records, [])
