"""Offline browser regressions for credentials and stale job responses.

Run from the project root: python tools/check_client_credentials.py
The real dashboard talks only to synthetic API routes on a local static server.
"""

from email.parser import BytesParser
from email.policy import default
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
from urllib.parse import parse_qs, urlsplit

from playwright.sync_api import expect, sync_playwright


CAPABILITIES = {"defaults": {"provider": "ollama"}, "formats": [".txt", ".md"],
                "pdf": {"available": False}, "deletion_available": True}


def browser_turn(page):
    page.evaluate("() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")


def upload_cv(page):
    page.locator("#cvFileInput").set_input_files({"name": "synthetic.txt", "mimeType": "text/plain",
                                                 "buffer": b"Synthetic candidate source"})
    page.locator("#jdTextInput").fill("Python engineering and testing.")


def multipart_fields(request):
    header = f"Content-Type: {request.headers['content-type']}\r\nMIME-Version: 1.0\r\n\r\n".encode()
    message = BytesParser(policy=default).parsebytes(header + request.post_data_buffer)
    return {part.get_param("name", header="content-disposition"): part.get_content()
            for part in message.iter_parts() if part.get_filename() is None}


class SyntheticAPI:
    def __init__(self, page, base_url, *, waiting=False, held_endpoint=None, delayed_capabilities=False):
        self.waiting = waiting
        self.held_endpoint = held_endpoint
        self.delayed_capabilities = delayed_capabilities
        self.held = []
        self.held_capabilities = []
        self.held_b_status = []
        self.hold_b_status = False
        self.reject_questionnaire = False
        self.requests = []
        self.contexts = {}
        self.results_count = {}
        page.route("**/*", lambda route: route.continue_() if route.request.url.startswith(base_url) else route.abort())
        page.route("**/api/**", self.respond)

    def result_payload(self, identity):
        return {"status": "completed", "artifact_revision": 1, "source_revision": "source-" + identity,
                "job_context": self.contexts[identity], "deliverables_available": True, "pdf_available": False,
                "cv_markdown": "# Candidate " + identity, "gap_analysis": "Roadmap " + identity,
                "claims": [{"category": "name", "value": "Candidate " + identity, "line_number": 1,
                            "status": "REVIEW", "reason": "Synthetic review"}]}

    def review_payload(self, identity):
        return {**self.result_payload(identity), "sources": [{"record_id": "source-" + identity,
                "source_role": "candidate_material", "source_file": "synthetic.txt", "text": "Candidate " + identity}]}

    def status_payload(self, identity):
        return {"status": "needs_info" if identity == "A" and self.waiting else "completed",
                "artifact_revision": 1, "job_context": self.contexts[identity],
                "questionnaire": [{"field_name": "Full name", "label": "Full name", "question": "Confirm your name."}]}

    def should_hold(self, endpoint, method, identity):
        if identity != "A":
            return False
        if self.held_endpoint in {"review-results", "reformat-results"}:
            return endpoint == "results" and self.results_count[identity] > 1
        if self.held_endpoint == "review-get":
            return endpoint == "review" and method == "GET"
        if self.held_endpoint == "review":
            return endpoint == "review" and method == "POST"
        return endpoint == self.held_endpoint

    def respond(self, route):
        request = route.request
        parsed = urlsplit(request.url)
        endpoint = parsed.path.rsplit("/", 1)[-1]
        if endpoint == "capabilities":
            if self.delayed_capabilities:
                self.held_capabilities.append(route)
            else:
                route.fulfill(json=CAPABILITIES)
            return
        payload = multipart_fields(request) if endpoint == "run" else request.post_data_json if request.method == "POST" else {}
        identity = payload.get("job_id") or parse_qs(parsed.query).get("job_id", [None])[0]
        self.requests.append({"endpoint": endpoint, "method": request.method, "job_id": identity, "payload": payload})
        if endpoint == "run":
            identity = "A" if not self.contexts else "B"
            self.contexts[identity] = {"provider": payload["provider"], "base_url": payload.get("base_url", ""),
                                       "model": payload.get("model", ""), "requires_api_key": bool(payload.get("api_key"))}
            route.fulfill(json={"job_id": identity, "status": "queued", "job_context": self.contexts[identity]})
            return
        if endpoint == "results":
            self.results_count[identity] = self.results_count.get(identity, 0) + 1
        if self.should_hold(endpoint, request.method, identity):
            self.held.append(route)
            return
        if endpoint == "status" and identity == "B" and self.hold_b_status:
            self.held_b_status.append(route)
            return
        if endpoint == "status":
            route.fulfill(json=self.status_payload(identity))
        elif endpoint == "results":
            route.fulfill(json=self.result_payload(identity))
        elif endpoint == "review" and request.method == "GET":
            route.fulfill(json=self.review_payload(identity))
        else:
            if endpoint == "submit-questionnaire" and self.reject_questionnaire:
                route.fulfill(status=503, json={"error": "Synthetic queue is full"})
                return
            if endpoint == "submit-questionnaire":
                self.waiting = False
            route.fulfill(json={"status": "deleted" if endpoint == "delete-job" else "queued"})

    def posted(self, endpoint):
        return [request["payload"] for request in self.requests if request["endpoint"] == endpoint and request["method"] == "POST"]


def check_delayed_capabilities(browser, base_url, page_errors):
    for status in (200, 503):
        page = browser.new_page()
        page.on("pageerror", lambda error: page_errors.append(str(error)))
        api = SyntheticAPI(page, base_url, delayed_capabilities=True)
        try:
            page.goto(base_url, wait_until="domcontentloaded")
            page.locator("#providerSelect").select_option("claude")
            page.locator("#modelInput").fill("operator-model")
            page.locator("#apiKeyInput").fill("synthetic-claude-key")
            assert len(api.held_capabilities) == 1
            api.held_capabilities.pop().fulfill(status=status, json=CAPABILITIES if status == 200 else {"error": "Not ready"})
            browser_turn(page)
            expect(page.locator("#providerSelect")).to_have_value("claude")
            expect(page.locator("#modelInput")).to_have_value("operator-model")
            expect(page.locator("#apiKeyInput")).to_have_value("synthetic-claude-key")
            upload_cv(page)
            page.locator("#runBtn").click()
            expect(page.locator("#resultsPanel")).to_be_visible()
            submitted = api.posted("run")[0]
            assert submitted["provider"] == "claude" and submitted["model"] == "operator-model"
            assert submitted["api_key"] == "synthetic-claude-key"
            expect(page.locator("#apiKeyInput")).to_have_value("")
        finally:
            page.close()


def check_original_job_credentials(browser, base_url, page_errors):
    for operation in ("retry-roadmap", "submit-questionnaire"):
        page = browser.new_page()
        page.on("pageerror", lambda error: page_errors.append(str(error)))
        api = SyntheticAPI(page, base_url, waiting=operation == "submit-questionnaire")
        api.reject_questionnaire = operation == "submit-questionnaire"
        try:
            page.goto(base_url)
            page.wait_for_load_state("networkidle")
            page.locator("#providerSelect").select_option("custom")
            page.locator("#baseUrlInput").fill("https://original.example.test/v1")
            page.locator("#modelInput").fill("synthetic-model")
            page.locator("#apiKeyInput").fill("synthetic-original-key")
            upload_cv(page)
            page.locator("#runBtn").click()
            if operation == "submit-questionnaire":
                expect(page.locator("#questionnaireModal")).to_have_class("modal-overlay open")
                page.locator("#resumeApiKeyInput").fill("synthetic-stale-resume-key")
                page.locator("#cancelQuestionnaireBtn").click()
            else:
                expect(page.locator("#resultsPanel")).to_be_visible()
            page.locator("#baseUrlInput").fill("https://other.example.test/v1")
            expect(page.locator("#resumeApiKeyInput")).to_have_value("")
            expect(page.locator("#apiKeyInput")).to_have_value("")
            page.locator("#apiKeyInput").fill("synthetic-wrong-endpoint-key")
            if operation == "submit-questionnaire":
                page.locator("#runBtn").click()
                page.locator(".q-answer").fill("Candidate A")
                key_input = page.locator("#resumeApiKeyInput")
                submit = page.locator("#submitAnswersBtn")
                expect(page.locator("#resumeJobContext")).to_contain_text("https://original.example.test/v1")
            else:
                page.get_by_role("tab", name="Gap Analysis Roadmap").click()
                key_input = page.locator("#roadmapApiKeyInput")
                submit = page.locator("#retryRoadmapBtn")
                expect(page.locator("#roadmapKeyPanel")).to_be_visible()
                expect(page.locator("#roadmapJobContext")).to_contain_text("https://original.example.test/v1")
            submit.click()
            browser_turn(page)
            assert not api.posted(operation), "A key for a different endpoint must not be sent to the original job"
            expect(key_input).to_be_focused()
            key_input.fill("synthetic-original-retry-key")
            submit.click()
            if operation == "submit-questionnaire":
                expect(page.locator("#questionnaireError")).to_contain_text("queue is full")
            else:
                expect(page.locator("#resultsPanel")).to_be_visible()
                browser_turn(page)
            assert api.posted(operation)[0]["api_key"] == "synthetic-original-retry-key"
            assert api.posted(operation)[0]["job_id"] == "A"
            key_input.fill("synthetic-reset-key")
            if operation == "submit-questionnaire":
                page.locator("#cancelQuestionnaireBtn").click()
            page.locator("#newJobBtn").click()
            for identity in ("apiKeyInput", "resumeApiKeyInput", "roadmapApiKeyInput"):
                expect(page.locator("#" + identity)).to_have_value("")
            expect(page.locator("#roadmapKeyPanel")).to_be_hidden()
            expect(page.locator("#resumeJobContext")).to_have_text("")
        finally:
            page.close()


def launch_held_operation(page, operation):
    if operation == "results":
        expect(page.locator("#statusBadge")).to_contain_text("Completed")
    elif operation == "submit-questionnaire":
        expect(page.locator("#questionnaireModal")).to_have_class("modal-overlay open")
        page.locator(".q-answer").fill("Candidate A")
        page.locator("#submitAnswersBtn").click()
        page.locator("#cancelQuestionnaireBtn").click()
    else:
        expect(page.locator("#resultsPanel")).to_be_visible()
        if operation == "delete-job":
            page.locator("#deleteJobPanel summary").click()
            page.locator("#confirmJobDeletion").check()
            page.locator("#deleteJobBtn").click()
        elif operation in {"review", "review-get", "review-results"}:
            page.get_by_role("tab", name="Fact-Check Audit").click()
            page.get_by_role("button", name="Review", exact=True).click()
            if operation != "review-get":
                expect(page.locator("#factualReviewPanel")).to_be_visible()
                page.locator("#submitReviewBtn").click()
        elif operation in {"reformat", "reformat-results"}:
            page.get_by_role("tab", name="Tailored CV Preview").click()
            page.locator("#reformatBtn").click()
        else:
            page.get_by_role("tab", name="Gap Analysis Roadmap").click()
            page.locator("#retryRoadmapBtn").click()
    browser_turn(page)


def check_stale_job_responses(browser, base_url, page_errors):
    operations = ("delete-job", "review", "review-get", "review-results", "submit-questionnaire",
                  "retry-roadmap", "reformat", "reformat-results", "results")
    for operation in operations:
        for response_status in (200, 503):
            page = browser.new_page()
            page.on("pageerror", lambda error: page_errors.append(str(error)))
            api = SyntheticAPI(page, base_url, waiting=operation == "submit-questionnaire", held_endpoint=operation)
            try:
                page.goto(base_url)
                upload_cv(page)
                page.locator("#runBtn").click()
                launch_held_operation(page, operation)
                assert len(api.held) == 1, (operation, len(api.held))
                api.hold_b_status = True
                page.locator("#newJobBtn").click()
                page.locator("#runBtn").click()
                expect(page.locator("#statusBadge")).to_have_text("Queued")
                browser_turn(page)
                assert len(api.held_b_status) == 1
                success = api.review_payload("A") if operation == "review-get" else api.result_payload("A")
                api.held.pop().fulfill(status=response_status, json=success if response_status == 200 else
                                      {"error": "Late A failure", "code": "SYNTHETIC_ERROR"})
                browser_turn(page)
                expect(page.locator("#statusBadge")).to_have_text("Queued")
                expect(page.locator("#runBtn")).to_be_disabled()
                expect(page.locator("#resultsPanel")).to_be_hidden()
                expect(page.locator("#messageBox")).to_have_text("")
                expect(page.locator("#questionnaireError")).to_have_text("")
                assert len(api.held_b_status) == 1, "A completion must not replace B's status request"
                api.hold_b_status = False
                api.held_b_status.pop().fulfill(json=api.status_payload("B"))
                expect(page.locator("#resultsPanel")).to_be_visible()
                expect(page.locator("#cvMarkdownEditor")).to_have_value("# Candidate B")
            except Exception as error:
                raise AssertionError(f"Stale response scenario failed: {operation}, HTTP {response_status}") from error
            finally:
                page.close()


def main():
    class QuietStaticHandler(SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    web_dir = Path(__file__).resolve().parents[1] / "cv_engine" / "web"
    handler = partial(QuietStaticHandler, directory=str(web_dir))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page_errors = []
            try:
                base_url = f"http://127.0.0.1:{httpd.server_port}"
                check_delayed_capabilities(browser, base_url, page_errors)
                check_original_job_credentials(browser, base_url, page_errors)
                check_stale_job_responses(browser, base_url, page_errors)
                assert not page_errors, page_errors
            finally:
                browser.close()
        print("Client boundary regressions passed: delayed defaults, original-job keys, reset, stale responses.")
    finally:
        httpd.shutdown()
        httpd.server_close()


if __name__ == "__main__":
    main()
