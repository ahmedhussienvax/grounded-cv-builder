"""Real local API/browser journey; only the LLM boundary is mocked, using synthetic data."""

import io
import contextlib
import tempfile
import threading
import json
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from playwright.sync_api import sync_playwright, expect
from cv_engine.config import EngineConfig
from cv_engine.service import JobService
from cv_engine.server import create_server


SOURCE = """# Maya Noor
maya@example.test | +201012345678
EDUCATION
Bachelor of Science, Example University, 2025
SKILLS
Python
PROJECTS
- Built a Python application for student scheduling and documented the complete installation workflow.
"""


def run_browser(url, output):
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(url)
        page.wait_for_load_state("networkidle")
        page.locator("#cvFileInput").set_input_files({"name": "synthetic.txt", "mimeType": "text/plain", "buffer": SOURCE.replace("# Maya Noor\n", "").encode()})
        page.locator("#jdTextInput").fill("Python and SQL required for software development. " * 10)
        page.locator("#runBtn").focus()
        page.keyboard.press("Enter")
        expect(page.locator("#questionnaireModal")).to_have_class("modal-overlay open")
        page.locator('.q-answer[data-field="Full name"]').fill("Maya Noor")
        page.keyboard.press("Escape")
        page.locator("#runBtn").click()
        expect(page.locator('.q-answer[data-field="Full name"]')).to_have_value("Maya Noor")
        page.locator("#submitAnswersBtn").focus()
        page.keyboard.press("Enter")
        expect(page.locator("#statusBadge")).to_contain_text("Factual Review", timeout=15000)
        page.get_by_role("tab", name="Fact-Check Audit").click()
        row = page.locator("#auditTableBody tr").filter(has_text="SQL").first
        row.get_by_role("button", name="Review").focus()
        page.keyboard.press("Enter")
        page.locator("#reviewActionSelect").select_option("evidence")
        page.locator("#reviewEvidenceInput").fill("Skills: SQL")
        page.locator("#reviewAuthorInput").fill("Synthetic reviewer")
        page.locator("#reviewConfirmation").check()
        page.locator("#submitReviewBtn").click()
        expect(page.locator("#statusBadge")).to_contain_text("Completed", timeout=15000)
        page.get_by_role("tab", name="Tailored CV Preview").click()
        expect(page.locator("#downloadDocxBtn")).not_to_have_attribute("href", "#")
        page.locator("#cvMarkdownEditor").fill(SOURCE)
        page.locator("#reformatBtn").click()
        expect(page.locator("#messageBox")).to_contain_text("DOCX rebuilt", timeout=15000)
        page.reload()
        expect(page.locator("#resultsPanel")).to_be_visible(timeout=15000)
        job_id = page.evaluate("clientState.jobId")
        other = browser.new_page()
        other.on("pageerror", lambda error: errors.append(str(error)))
        other.goto(url)
        other.evaluate("jobId => {clientState.jobId = jobId; startPolling(jobId);}", job_id)
        expect(other.locator("#resultsPanel")).to_be_visible(timeout=15000)
        other.get_by_role("tab", name="Tailored CV Preview").click()
        unsaved = SOURCE + "\n\n"
        other.locator("#cvMarkdownEditor").fill(unsaved)
        page.get_by_role("tab", name="Tailored CV Preview").click()
        newer = SOURCE.replace("Python\nPROJECTS", "Python\n\nPROJECTS")
        page.locator("#cvMarkdownEditor").fill(newer)
        page.locator("#reformatBtn").click()
        expect(page.locator("#messageBox")).to_contain_text("DOCX rebuilt", timeout=15000)
        for _ in range(2):
            other.locator("#reformatBtn").click()
            expect(other.locator("#reformatBtn")).to_be_enabled(timeout=15000)
            expect(other.locator("#messageBox")).to_contain_text("Sources or draft changed", timeout=15000)
            expect(other.locator("#cvMarkdownEditor")).to_have_value(unsaved)
        other.get_by_role("tab", name="Fact-Check Audit").click()
        other.locator("#auditTableBody").get_by_role("button", name="Review").first.click()
        expect(other.locator("#messageBox")).to_contain_text("before factual review", timeout=15000)
        expect(other.locator("#factualReviewPanel")).not_to_be_visible()
        other.get_by_role("tab", name="Tailored CV Preview").click()
        other.locator("#reloadDraftBtn").click()
        expect(other.locator("#cvMarkdownEditor")).to_have_value(newer, timeout=15000)
        other.locator("#cvMarkdownEditor").fill(SOURCE)
        other.locator("#reformatBtn").click()
        expect(other.locator("#messageBox")).to_contain_text("DOCX rebuilt", timeout=15000)
        other.close()
        page.reload()
        expect(page.locator("#resultsPanel")).to_be_visible(timeout=15000)
        axe_path = Path(".qa/ui/node_modules/axe-core/axe.min.js")
        if axe_path.is_file():
            page.evaluate(axe_path.read_text(encoding="utf-8"))
            violations = page.evaluate("async () => (await axe.run(document, {runOnly: {type:'tag', values:['wcag2a','wcag2aa','wcag21aa']}})).violations")
            (output / "accessibility.json").write_text(json.dumps(violations, indent=2), encoding="utf-8")
            assert not violations, [(entry['id'], entry['description']) for entry in violations]
        page.get_by_role("tab", name="Gap Analysis Roadmap").click()
        page.locator("#retryRoadmapBtn").click()
        expect(page.locator("#gapAnalysisView")).to_contain_text("90-Day", timeout=15000)
        for width in (390, 768, 1440):
            page.set_viewport_size({"width": width, "height": 950})
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), f"Horizontal overflow at {width}"
            page.screenshot(path=str(output / f"dashboard-{width}.png"), full_page=True)
        page.locator("#uiLanguageSelect").select_option("ar")
        expect(page.locator("html")).to_have_attribute("dir", "rtl")
        page.screenshot(path=str(output / "dashboard-arabic.png"), full_page=True)
        page.locator("#uiLanguageSelect").select_option("en")
        page.locator("#deleteJobPanel summary").click()
        page.locator("#confirmJobDeletion").check()
        page.locator("#deleteJobBtn").click()
        expect(page.locator("#messageBox")).to_contain_text("deleted")
        page.locator("#newExpInput").fill("Unsent synthetic note retained after stopping")
        page.locator("#stopEngineBtn").focus()
        page.keyboard.press("Enter")
        expect(page.locator("#statusBadge")).to_contain_text("offline", timeout=10000)
        expect(page.locator("#newExpInput")).to_have_value("Unsent synthetic note retained after stopping")
        expect(page.locator("#runBtn")).to_be_disabled()
        expect(page.locator("#newJobBtn")).to_be_disabled()
        assert not errors, errors
        browser.close()


def main():
    output = Path(".qa/browser").resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cv_live_ui_") as directory, contextlib.redirect_stdout(io.StringIO()):
        service = JobService(Path(directory), EngineConfig(llm_provider="ollama"))
        server = create_server(port=0, service=service)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def reply(system, user, cfg=None):
            return "# 90-Day Roadmap\nConfirm SQL requirements with the client and set measurable milestones." if "=== VERIFIED CV ===" in user else SOURCE.replace("Python\n", "Python, SQL\n")

        try:
            with patch("cv_engine.rewriter._call_llm", side_effect=reply):
                run_browser(f"http://127.0.0.1:{server.server_port}", output)
        finally:
            server.shutdown()
            server.server_close()
            service.stop()
    print("Live local browser journey passed: intake/resume, factual review, edit, stale-save recovery, reload, roadmap, layouts, deletion, idle stop.")


if __name__ == "__main__":
    main()
