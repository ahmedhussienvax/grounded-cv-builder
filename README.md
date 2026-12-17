# Grounded CV Builder

A local tool that drafts a tailored CV from a candidate's own materials and then checks every
claim in the draft against those sources, so an LLM rewrite cannot quietly add experience the
candidate does not have. The application and Python package are named CV Engine (`cv_engine`).

**Engineering highlights**

- **Claim-level provenance.** Source text is recorded with content hashes and line
  coordinates (`cv_engine/provenance.py`); the verifier (`cv_engine/verifier.py`) reports
  which draft statements are supported, and unsupported ones are held for human review.
- **English, Arabic and mixed-language** input and output, including DOCX layout and optional
  PDF conversion through Word or LibreOffice, with OCR for scanned sources.
- **Provider-agnostic rewriting** (OpenAI, Claude, Gemini, Ollama or a custom endpoint);
  intake, questionnaire and review still work without any model configured.
- **Local security boundary:** loopback binding, Host/Origin checks and a per-session
  mutation token for the browser dashboard.
- **Reproducible builds:** hash-locked dependencies, `pip-audit`, and CI on Windows and
  Linux running 241 unit tests plus browser and accessibility checks.

Built with AI coding assistants. I defined the requirements, the factual-review rules and the
acceptance checks. No client material is included; tests use synthetic candidates.
Licensed under [MIT](LICENSE).

---

CV Engine is a local, single-operator tool for drafting a CV from candidate materials, reviewing factual claims, and preparing a separate career roadmap. The CLI and browser use the same pipeline.

The local release supports English, Arabic and mixed sources, DOCX output, and optional PDF conversion. Remote hosting and independent user accounts are outside this release. Factual checks are deterministic and conservative: a lexical match is an audit aid, not proof of a person's real-world history.

## Install and start

Python **3.12** is the tested runtime. From the project directory:

```powershell
python -m pip install --require-hashes -r requirements.lock
python -m pip install --no-deps .
python -m cv_engine --doctor
python -m cv_engine --ui
```

The lock installs the tested OpenAI, Claude, OCR and optional Windows PDF profiles. For a smaller installation, install the base package and the extras you use, such as `python -m pip install ".[openai,ocr]"`. Gemini and Ollama use the core requests dependency. The development lock also supplies Playwright, Ruff and pip-audit.

`--doctor` makes no provider requests. It reports missing dependencies/configuration, selected models, local OCR and PDF capability, and retention settings. It returns 1 when configuration needs attention. The dashboard can still accept materials and ask for missing facts without a configured rewrite key.

The dashboard binds to `127.0.0.1:5000`. Use `--no-browser` for a headless service. The alternative launcher, `python web_app.py`, reads `HOST` and `PORT`.

On Windows, double-click `start.cmd` to start the dashboard and open the browser after readiness. It runs in UTF-8 from its own folder and uses `.venv` when present, otherwise the tested `.qa/venv`, then Python on PATH. Keep its terminal open while using the app. Command-line options also work, for example `start.cmd --port 5001 --no-browser`; `CV_ENGINE_PORT` sets the CLI's default port.

Launching again reuses only a ready CV Engine instance with the same project path and job store. Another app or workspace on that port produces an error; choose another `--port`. **Stop engine** in the header stops an idle instance and keeps saved jobs and original materials. Active work or readers return a busy message; wait and retry. Ctrl+C also shuts down the foreground service, waiting for admitted work and storage cleanup to finish. After stopping, reopen `start.cmd` to use the saved jobs.

Browser mutations require a session token sent in `X-CV-Engine-Token` and reject a mismatched Origin. The served dashboard supplies this token in its page metadata; it is neither a provider key nor a persistent credential. A page from a previous service session must be reloaded before sending changes. Copy unsaved edits before reloading.

Browser API reads use the dashboard's own origin, including its port. Other localhost websites are not granted cross-origin access.
The former `CV_ENGINE_ALLOWED_ORIGINS` setting has been retired; it no longer widens browser access.

## Provider settings and data flow

Choose a provider and an accessible **model ID** in the dashboard or environment. Remote provider models have no preset; previous router-specific and retired presets were removed. Model availability and account access are not checked by the offline doctor.

| Provider | Key | Rewrite model | Vision model | Endpoint |
|---|---|---|---|---|
| OpenAI | OPENAI_API_KEY | OPENAI_MODEL | OPENAI_VISION_MODEL | OPENAI_BASE_URL, optional |
| OpenAI-compatible custom/router | CUSTOM_API_KEY | CUSTOM_MODEL | CUSTOM_VISION_MODEL | CUSTOM_BASE_URL |
| Gemini REST | GEMINI_API_KEY | GEMINI_MODEL | GEMINI_VISION_MODEL | Fixed Google endpoint |
| Claude | ANTHROPIC_API_KEY | ANTHROPIC_MODEL | ANTHROPIC_VISION_MODEL | SDK default |
| Ollama | None | OLLAMA_MODEL | CV_ENGINE_OLLAMA_VISION_MODEL | OLLAMA_BASE_URL |

An empty vision model falls back to the selected rewrite model. Set an image-capable vision model explicitly when needed. Missing vision configuration can use local Tesseract when its binary, language packs and Python wrapper are installed.

Copy [.env.example](.env.example) to `.env` to configure defaults. Environment variables take precedence over loaded files. Auth files load at process startup; restart after changing them. Legacy `CV_ENGINE_*_MODEL`, router environment names, `CV_ENGINE_OLLAMA_URL`, and vision aliases remain supported.

For a local Antigravity Manager, set `CV_ENGINE_LLM_PROVIDER=custom`, `CUSTOM_BASE_URL=http://127.0.0.1:8045/v1`, and `CUSTOM_API_KEY` to the manager's private access key. Set `CUSTOM_MODEL` and `CUSTOM_VISION_MODEL` to an accessible model ID from `agy models`. The 2026-11-07 live check confirmed `gemini-3.8-flash-high`, including a completion request even though that manager's `/v1/models` catalog omitted it. The manager uses its signed-in Antigravity accounts; Gemini processing remains in Google's cloud. With CV Engine in Docker Desktop on Windows, use `http://host.docker.internal:8045/v1` for the manager on the host.

Candidate text, notes, certificates, answers and necessary OCR images are sent to the selected provider during generation. Company research uses only an operator-configured page and never searches candidate details. Uploaded files, extracted evidence, drafts, revisions, audits and logs remain in the local job store.

Request keys remain in memory and are excluded from job state and browser storage. Resume and roadmap retry require a request key to be entered again when the original job used one. Endpoint overrides require their own request key, HTTPS except for localhost, and cannot inherit a server key. These URL checks are a local policy, not a hosted egress sandbox.

## Workflow

1. Parse PDF, DOCX, Markdown, text or supported images, retaining source positions and extraction warnings.
2. Ask for missing essential facts. Graduate profiles can proceed with identity/contact, education, skills and a JD; optional omissions and explicit N/A do not force invented experience.
3. Compare the same canonical JD vocabulary before and after drafting.
4. Generate and structurally validate a draft.
5. Verify its claims against candidate evidence, including role context, signs, units, ranges, direction, skill negation and credential status.
6. Publish an immutable verified CV revision and format DOCX/PDF.
7. Generate the roadmap against that verified CV and its final coverage report.

A roadmap failure produces `partial_success`: the verified CV stays downloadable. Regenerate the roadmap independently in the dashboard. Edits reverify the entire CV and mark previous roadmap advice stale.

Editor saves compare the artifact, source and draft revisions loaded by that editor. A stale tab receives `REVISION_CONFLICT` and retains its unsaved text. Copy that text, use **Replace editor with latest saved draft**, review the current version, and reapply the intended changes. Refreshing results does not automatically rebase an unsaved draft.

A blocked job shows its editable draft, claim, original/active source, source location and review reason. The review controls can correct the draft, correct OCR after checking the original, add client-confirmed evidence, or keep a claim unresolved. Corrections record the reviewer, confirmation method, timestamp, affected claim and source/draft revisions. Original uploads and base source records stay intact. New evidence must include role context for employment facts. JD, preferences and research cannot confirm candidate facts.

Review is required for uncertain translations or paraphrases that the lexical verifier cannot ground. Arabic names, digits, month/date labels and section labels are supported, with RTL properties and LTR contact runs in DOCX. This is not a claim of exhaustive dialect, transliteration or semantic-language coverage.

## CLI

A drop folder can contain an old CV, `job_description.txt`, `new_experiences.txt`, a `certificates/` directory, images, and `questionnaire_answers.txt`.

```powershell
python -m cv_engine ./synthetic_candidate --provider ollama --model llama3 --skip-research --no-pdf
python -m cv_engine ./synthetic_candidate --provider custom --model your-model-id --cv ./synthetic_candidate/cv.pdf
python -m cv_engine ./synthetic_candidate --language ar --direction rtl --pages 2 --max-words 1200
```

Supply a provider key and model through the environment for remote APIs. With multiple candidate CV files, select one with `--cv`. The deprecated `--model <provider>` syntax still warns and forwards to `--provider`.

| Exit code | Meaning |
|---|---|
| 0 | Verified CV delivered, including partial roadmap success |
| 1 | Input, configuration or processing failure |
| 2 | Questionnaire generated; answer the requested fields and rerun |
| 3 | Requires factual review |
| 4 | Structural output blocked; draft retained |

## Artifacts and keyword coverage

The output contains a `manifest.json` and immutable `revisions/rev_N/` directories. Each manifest binds file hashes, source/draft revisions, verification, coverage and capability outcomes. Latest previews/downloads fail closed on missing or corrupt authority. Explicit `?revision=N` requests access a clearly older revision.

The output includes CV Markdown/DOCX, PDF where available, the editable draft, verification report, original/active source JSON and attributed review history. The roadmap appears only after its own successful generation. Top-level files are compatibility mirrors; revision paths from the manifest are authoritative.

**JD keyword coverage** counts each recognized concept once, shows the original JD span and matched CV text, and distinguishes required/preferred terms and negation. All concepts have equal weight. No recognized terms yields `insufficient_terms`, not a 0% fit judgment. The taxonomy includes technical, accounting, administrative, healthcare and trade terms. Coverage is not an ATS ranking or hiring probability.

## PDF and document quality

The automatic PDF backend uses **LibreOffice**. The container includes LibreOffice, Arabic fonts, Poppler and Tesseract with Arabic/English packs. On Windows, install LibreOffice for automatic PDF generation.

Microsoft Word is an explicit optional backend: install the Windows PDF profile and Word, then set `CV_ENGINE_PDF_BACKEND=word`. Conversion launches a separate Word process with global add-ins and startup macros disabled, binds automation to its recorded process, opens the staged DOCX read-only, and saves PDF using the installed Word interfaces. The 2026-11-07 checks passed English, Arabic and mixed fixtures on this machine's Word 16.0. The earlier work-file/automation failures are recorded with their repairs in the implementation record. `disabled`, `unavailable` and `failed` PDF outcomes are reported separately; DOCX delivery remains usable.

Conversion has a bounded process deadline, a per-operation profile/temp directory and one conversion slot. A timeout terminates the owned conversion process. Native parsing uses credential-free, killable subprocesses; this is cancellation and credential separation, not an OS sandbox.

Word's known COM busy responses get bounded retries. Failures report their startup/open/export stage and HRESULT without document text. Process cleanup checks PID, creation time and executable identity; it does not attach to or quit another Word session. Automatic PDF selection still uses LibreOffice.

Formatting uses Word title/heading/list styles and checks visible DOCX text against the approved draft. Direction controls do not translate factual names or titles. Page targets and word budgets guide generation; measured PDF overflow creates a warning and does not silently drop facts or shrink text indefinitely.

## Storage, privacy and local operation

The default web store is `jobs/`; override it with `CV_ENGINE_JOBS_DIR`. Retention defaults to **0**, preserving inactive jobs until manual deletion. Set `CV_ENGINE_RETENTION_DAYS=1–365` for expiry. Cleanup skips active jobs and current readers. The dashboard deletion control removes a job's uploads, evidence, revisions and logs, and previous links stop working. Removal is ordinary filesystem deletion, not secure erasure.

The loaded-job cache is bounded, with inactive jobs restored lazily from disk. Logs and telemetry are bounded; status supports incremental log cursors. Two workers and four admitted jobs are the defaults. Full capacity returns 503, concurrent job mutations return 409, and retry/scheduling failures preserve ownership or restore the reservation.

Provider retries stay within the job deadline and attempt budget. Explicit HTTP status codes determine retry behavior: 429/500/502/503/504 can retry; 400/401/403/404/422 stop immediately. `CV_ENGINE_MAX_RETRIES=0` allows one initial completion call; a positive value limits total attempts per completion.

A persistent OS storage lock prevents another process sharing the same store. Its file remains after release; file presence alone does not indicate a running service. Restart restores waiting/completed jobs and marks interrupted work failed without replaying provider calls. Existing older advice should be reviewed or regenerated using the new roadmap workflow.

See [deploy/OPERATIONS.md](deploy/OPERATIONS.md) for the local container, proxy, backup, recovery and rollback procedures. The image runs non-root; Compose publishes on host localhost and uses a named volume, read-only root filesystem, temporary filesystem and resource limits. Remote mode is rejected. Do not expose this release as an authenticated multi-user service.

## Verification

```powershell
python -m pip install --require-hashes -r requirements-dev.lock
python -m unittest discover -s cv_engine -t . -p 'test*.py' -q
ruff check cv_engine tools
python -m cv_engine --help
python -m playwright install chromium
npm install --prefix .qa/ui axe-core@4.14.0 --no-audit --no-fund
python tools/check_ui.py
python tools/check_live_ui.py
```

Tests use temporary synthetic data. The test bootstrap overrides inherited operator storage and blocks external network connections. The installed SDK profiles use mocked HTTP transports; explicit live-provider checks are separate and recorded for the selected provider/model. Browser checks cover synthetic API responses and a separate real local API/browser journey. The live journey also checks Axe when its local script is installed, focus/recovery, viewport overflow and deletion.

For document QA, run `python tools/check_documents.py` with an installed PDF backend, or run it in the image with a writable output mount. It generates synthetic DOCX/PDF files and page PNGs for inspection. The CI definition runs these local checks on Windows/Linux Python 3.12 and the container; it contains no deployment or publication step.

The checker honors the configured converter; `python tools/check_documents.py --backend word` explicitly tests the installed Windows Word profile. It uses the installed PDFium renderer when Poppler is absent, and checks that conversion preserves each original DOCX. For a bounded live synthetic acceptance run, use `python tools/check_live_provider.py --live --complete --pdf`; a blocked model draft is corrected with the original synthetic source before delivery and roadmap generation. [Current local acceptance](docs/LOCAL_RELEASE_ACCEPTANCE.md) records package disposition and the latest results.

Refresh locks deliberately with uv, rerun the checks, and inspect the dependency audit:

```powershell
uv pip compile pyproject.toml --extra openai --extra claude --extra ocr --extra pdf --universal --generate-hashes --output-file requirements.lock
uv pip compile pyproject.toml --all-extras --universal --generate-hashes --output-file requirements-dev.lock
pip-audit -r requirements.lock --disable-pip --no-deps
```

Private client folders and runtime data remain ignored by Git.

## Reviewed release follow-up

The 2026-11-07 independent review closed credential-context, stale response, job ownership, shutdown, retention, review-hold and named-source-identity findings. `tools/check_client_credentials.py` exercises the current dashboard against synthetic delayed API responses. `tools/check_live_provider.py --live` explicitly enables bounded real provider calls using generated synthetic inputs; it needs provider/key/model configuration in the ignored `.env` file. It does not accept client input folders and its results stay under `.qa/`.

The selected Antigravity `gemini-3.8-flash-high` profile passed live text-generation and vision checks on 2026-11-07. The generated CV required factual review; replacing unsupported wording with the original synthetic source passed all 12 claims, produced DOCX, and enabled a live roadmap request. The original blocked revision remains available. This evidence covers the tested local proxy/model setup; other provider profiles retain their separate interoperability limits.

Retries preserve the existing total-attempt cap for positive `CV_ENGINE_MAX_RETRIES` values; zero now performs one initial attempt with no retries. Older named-field source records remain readable when unambiguous; conflicting legacy identities require re-extraction rather than silently dropping evidence.
