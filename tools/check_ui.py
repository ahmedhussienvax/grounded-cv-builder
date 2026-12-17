"""Offline browser regression checks; requires Playwright and its Chromium browser.

Run from the project root: python tools/check_ui.py
The HTML is real; only HTTP API responses are synthetic. No provider is called.
"""

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading

from playwright.sync_api import expect, sync_playwright


def check_browser(base_url):
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page()
        errors = []
        dialogs = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("dialog", lambda dialog: (dialogs.append(dialog.message), dialog.accept()))
        payload = '<img src=x onerror="document.body.dataset.injected=1">'
        state = {"status": "completed"}

        def api_response(route):
            endpoint = route.request.url.split("?")[0].rsplit("/", 1)[-1]
            if endpoint == "run":
                route.fulfill(json={"job_id": "synthetic", "status": "queued"})
            elif endpoint == "status":
                route.fulfill(json={
                    "status": state["status"], "completed_steps": [],
                    "questionnaire": [{"field_name": "Full name", "question": "Your name?"}],
                })
            elif endpoint == "results":
                released = state["status"] == "completed"
                route.fulfill(json={
                    "status": state["status"], "deliverables_available": released,
                    "pdf_available": False, "verification_passed": released,
                    "cv_markdown": "# Example Candidate" if released else "",
                    "draft_markdown": "# Unsupported edit" if not released else "",
                    "matched_keywords": [payload], "missing_keywords": [payload],
                    "claims": [{"category": "company", "value": payload,
                                "source_match": payload, "status": "REVIEW",
                                "confidence": 0, "verified": False}],
                })
            elif endpoint == "reformat":
                state["status"] = "blocked_hallucination"
                route.fulfill(status=409, json={
                    "status": state["status"], "verification_passed": False,
                    "error": "Edited CV requires factual review",
                })
            elif endpoint == "submit-questionnaire":
                assert route.request.post_data_json["answers"] == {"Full name": "Example Candidate"}
                route.fulfill(status=503, json={"error": "Queue is full"})
            else:
                route.fulfill(status=404, json={"error": "Unknown test endpoint"})

        page.route("**/*", lambda route: route.continue_()
                   if route.request.url.startswith(base_url) else route.abort())
        page.route("**/api/**", api_response)
        page.goto(base_url)
        page.wait_for_load_state("networkidle")
        page.locator("#certFileInput").set_input_files({
            "name": payload + ".txt", "mimeType": "text/plain", "buffer": b"certificate",
        })
        expect(page.locator("#certList")).to_contain_text(payload)
        expect(page.locator("#certList img")).to_have_count(0)
        page.locator("#cvFileInput").set_input_files({
            "name": "old_cv.txt", "mimeType": "text/plain", "buffer": b"Example Candidate",
        })
        page.locator("#jdTextInput").fill("Python engineer " * 40)
        page.locator("#runBtn").click()
        expect(page.locator("#resultsPanel")).to_be_visible()
        expect(page.locator("#matchedKeywords")).to_contain_text(payload)
        expect(page.locator("#matchedKeywords img")).to_have_count(0)
        page.get_by_role("tab", name="Fact-Check Audit").click()
        expect(page.locator("#auditTableBody")).to_contain_text(payload)
        expect(page.locator("#auditTableBody img")).to_have_count(0)
        page.get_by_role("tab", name="Tailored CV Preview").click()
        expect(page.locator("#downloadPdfBtn")).to_have_attribute("href", "#")
        page.reload()
        expect(page.locator("#resultsPanel")).to_be_visible()
        page.get_by_role("tab", name="Tailored CV Preview").click()
        page.locator("#reformatBtn").click()
        expect(page.locator("#downloadDocxBtn")).to_have_attribute("href", "#")
        expect(page.locator("#messageBox")).to_contain_text("factual review")

        state["status"] = "needs_info"
        # Browsers intentionally clear file inputs on reload.
        page.locator("#cvFileInput").set_input_files({
            "name": "old_cv.txt", "mimeType": "text/plain", "buffer": b"Example Candidate",
        })
        page.locator("#jdTextInput").fill("Python engineer " * 40)
        page.locator("#runBtn").click()
        expect(page.locator("#questionnaireModal")).to_have_class("modal-overlay open")
        page.locator(".q-answer").fill("Example Candidate")
        page.get_by_role("button", name="Submit Answers & Continue Pipeline").click()
        expect(page.locator("#questionnaireModal")).to_have_class("modal-overlay open")
        expect(page.locator(".q-answer")).to_have_value("Example Candidate")
        page.get_by_role("button", name="Cancel").click()

        # Test blocked_structure recovery (Finding 11)
        state["status"] = "blocked_structure"
        page.locator("#newJobBtn").click()
        page.locator("#cvFileInput").set_input_files({
            "name": "old_cv.txt", "mimeType": "text/plain", "buffer": b"Example Candidate",
        })
        page.locator("#runBtn").click()
        expect(page.locator("#statusBadge")).to_contain_text("Structure Incomplete")
        expect(page.locator("#resultsPanel")).to_be_visible()
        expect(page.locator("#downloadDocxBtn")).to_have_attribute("href", "#")
        expect(page.locator("#downloadPdfBtn")).to_have_attribute("href", "#")
        page.get_by_role("tab", name="Tailored CV Preview").click()
        expect(page.locator("#cvMarkdownEditor")).to_have_value("# Unsupported edit")
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    web_dir = Path(__file__).resolve().parents[1] / "cv_engine" / "web"
    handler = partial(SimpleHTTPRequestHandler, directory=str(web_dir))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        check_browser(f"http://127.0.0.1:{server.server_port}")
        print("Browser regressions passed: safe text, blocked edits, preserved answers.")
    finally:
        server.shutdown()
        server.server_close()
