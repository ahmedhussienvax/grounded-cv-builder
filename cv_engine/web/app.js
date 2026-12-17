'use strict';

const clientState = {
  jobId: null, artifactRevision: 0, stateRevision: 0, sourceRevision: '', phase: 'ready', epoch: 0,
  pollTimer: null, pollController: null, failures: 0, logSequence: 0, busy: false,
  cv: null, jd: null, certs: [], questions: [], answers: new Map(), review: null, claimIndex: null,
  locale: 'en', jobContext: null,
  editorVersion: null, editorDirty: false,
};
const element = id => document.getElementById(id);
const terminalStates = new Set(['completed', 'partial_success', 'blocked_hallucination', 'blocked_structure', 'failed', 'cancelled']);
const stateLabels = {
  ready: 'Engine Ready', queued: 'Queued', running: 'Running', needs_info: 'Needs Info',
  awaiting_input: 'Needs Info', reformatting: 'Verifying edit', generating_roadmap: 'CV ready · Generating roadmap',
  completed: 'Completed ✓', partial_success: 'CV ready · Roadmap unavailable',
  blocked_hallucination: 'Requires Factual Review', blocked_structure: 'Structure Incomplete',
  failed: 'Failed · Recovery available', cancelled: 'Cancelled', not_found: 'Job not found',
  stopping: 'Engine stopping', stopped: 'Engine offline',
};
const arabicStates = {ready: 'المحرك جاهز', queued: 'في قائمة الانتظار', running: 'قيد المعالجة', needs_info: 'معلومات مطلوبة',
  awaiting_input: 'معلومات مطلوبة', reformatting: 'التحقق من التعديل', generating_roadmap: 'السيرة جاهزة · إعداد الخطة',
  completed: 'اكتملت المعالجة', partial_success: 'السيرة جاهزة · الخطة غير متاحة', blocked_hallucination: 'تتطلب مراجعة الحقائق',
  blocked_structure: 'البنية غير مكتملة', failed: 'تعذرت المعالجة · يمكن المحاولة مجدداً', not_found: 'لم يتم العثور على المهمة',
  stopping: 'جارٍ إيقاف المحرك', stopped: 'المحرك غير متصل'};
let modalReturnFocus = null;
let providerFormTouched = false;

function isCurrentJob(jobId, epoch) {
  return jobId === clientState.jobId && epoch === clientState.epoch;
}

function clearJobCredentials() {
  element('resumeApiKeyInput').value = '';
  element('roadmapApiKeyInput').value = '';
}

function clearProviderCredentials() {
  element('apiKeyInput').value = '';
  clearJobCredentials();
}

function providerContext() {
  return {provider: element('providerSelect').value,
          base_url: element('baseUrlInput').disabled ? '' : element('baseUrlInput').value.trim()};
}

function sameProviderContext(left, right) {
  const endpoint = context => (context.base_url || '').trim().replace(/\/+$/, '');
  return Boolean(left && right && left.provider === right.provider && endpoint(left) === endpoint(right));
}

function renderJobCredentials() {
  const context = clientState.jobContext;
  const description = context ? `Original job: ${context.provider}${context.model ? ' · ' + context.model : ''} · ${context.base_url || 'server-configured endpoint'}` : '';
  element('resumeJobContext').textContent = description;
  element('roadmapJobContext').textContent = description;
  element('roadmapKeyPanel').hidden = !context || (sameProviderContext(context, providerContext()) && !context.requires_api_key);
}

function setJobContext(context) {
  if (!context) return;
  if (!sameProviderContext(clientState.jobContext, context)) clearJobCredentials();
  clientState.jobContext = {provider: context.provider, base_url: context.base_url || '',
                           model: context.model || '', requires_api_key: Boolean(context.requires_api_key)};
  renderJobCredentials();
}

function jobCredential(inputId) {
  return element(inputId).value || (sameProviderContext(clientState.jobContext, providerContext()) ? element('apiKeyInput').value : '');
}

function notice(message, error = false) {
  const box = element('messageBox');
  box.textContent = message;
  box.hidden = !message;
  box.dataset.error = String(error);
}

function setBusy(busy) {
  clientState.busy = busy;
  for (const id of ['runBtn', 'reformatBtn', 'submitReviewBtn', 'retryRoadmapBtn', 'submitAnswersBtn']) {
    element(id).disabled = busy;
  }
}

function stopPolling() {
  clearTimeout(clientState.pollTimer);
  clientState.pollController?.abort();
  clientState.pollController = null;
}

function setLink(id, filename, available) {
  const link = element(id);
  const query = new URLSearchParams({job_id: clientState.jobId || '', file: filename});
  if (clientState.artifactRevision) query.set('revision', String(clientState.artifactRevision));
  link.href = available ? `/api/download?${query}` : '#';
  link.setAttribute('aria-disabled', String(!available));
  link.tabIndex = available ? 0 : -1;
  link.style.opacity = available ? '1' : '.5';
}

function setDownloadAvailability(jobId, available, pdfAvailable = false) {
  setLink('downloadDocxBtn', 'cv_tailored.docx', available);
  setLink('downloadPdfBtn', 'cv_tailored.pdf', available && pdfAvailable);
}

function resetResults() {
  clientState.editorVersion = null;
  clientState.editorDirty = false;
  element('resultsPanel').style.display = 'none';
  element('factualReviewPanel').hidden = true;
  for (const id of ['downloadDocxBtn', 'downloadPdfBtn', 'downloadGapBtn', 'downloadAuditBtn', 'downloadSourcesBtn', 'downloadReviewBtn']) {
    setLink(id, '', false);
  }
  element('cvMarkdownEditor').value = '';
}

function newJob() {
  stopPolling();
  clientState.epoch++;
  clientState.jobId = null;
  clientState.artifactRevision = 0;
  clientState.stateRevision = 0;
  clientState.sourceRevision = '';
  clientState.jobContext = null;
  clientState.questions = [];
  clientState.answers.clear();
  clientState.review = null;
  clientState.claimIndex = null;
  clientState.phase = 'ready';
  clientState.logSequence = 0;
  sessionStorage.removeItem('cv-engine-job');
  clearProviderCredentials();
  dismissQuestionnaire();
  modalReturnFocus = null;
  element('questionnaireError').textContent = '';
  element('reviewConfirmation').checked = false;
  element('confirmJobDeletion').checked = false;
  element('deleteJobBtn').disabled = true;
  renderJobCredentials();
  resetResults();
  setBusy(false);
  renderPhase('ready');
}

function renderCertBadges() {
  const list = element('certList');
  list.replaceChildren();
  clientState.certs.forEach((file, index) => {
    const badge = document.createElement('span');
    badge.className = 'file-badge';
    badge.append(file.name + ' ');
    const remove = document.createElement('button');
    remove.type = 'button';
    remove.className = 'remove-btn';
    remove.textContent = '×';
    remove.setAttribute('aria-label', `Remove ${file.name}`);
    remove.addEventListener('click', () => {clientState.certs.splice(index, 1); renderCertBadges();});
    badge.append(remove);
    list.append(badge);
  });
}

function bindUpload(zoneId, inputId, acceptFiles) {
  const zone = element(zoneId);
  const input = element(inputId);
  input.addEventListener('change', () => acceptFiles(Array.from(input.files)));
  zone.addEventListener('dragover', event => {event.preventDefault(); zone.classList.add('dragover');});
  zone.addEventListener('dragleave', () => zone.classList.remove('dragover'));
  zone.addEventListener('drop', event => {
    event.preventDefault();
    zone.classList.remove('dragover');
    acceptFiles(Array.from(event.dataTransfer.files));
  });
}

bindUpload('cvDropzone', 'cvFileInput', files => {
  clientState.cv = files[0] || null;
  element('cvFileLabel').textContent = clientState.cv ? '✓ ' + clientState.cv.name : 'Browse a CV';
});
bindUpload('jdDropzone', 'jdFileInput', files => {
  clientState.jd = files[0] || null;
  element('jdFileLabel').textContent = clientState.jd ? '✓ ' + clientState.jd.name : 'Browse a job description';
});
bindUpload('certDropzone', 'certFileInput', files => {clientState.certs.push(...files); renderCertBadges();});

function toggleCustomProviderFields() {
  const provider = element('providerSelect').value;
  const compatible = ['openai', 'agentrouter', 'openrouter', 'custom'].includes(provider);
  element('baseUrlContainer').hidden = !compatible;
  element('baseUrlInput').disabled = !compatible;
}
element('providerSelect').addEventListener('change', () => {
  providerFormTouched = true;
  clearProviderCredentials();
  element('baseUrlInput').value = '';
  element('modelInput').value = '';
  toggleCustomProviderFields();
  renderJobCredentials();
});
element('baseUrlInput').addEventListener('input', () => {
  providerFormTouched = true;
  clearProviderCredentials();
  renderJobCredentials();
});
for (const id of ['modelInput', 'apiKeyInput']) element(id).addEventListener('input', () => {providerFormTouched = true;});
toggleCustomProviderFields();

function switchTab(tabId, focus = false) {
  for (const button of document.querySelectorAll('[data-tab]')) {
    const active = button.dataset.tab === tabId;
    button.classList.toggle('active', active);
    button.setAttribute('aria-selected', String(active));
    button.tabIndex = active ? 0 : -1;
    if (active && focus) button.focus();
  }
  for (const tab of document.querySelectorAll('.tab-content')) {
    const active = tab.id === tabId;
    tab.classList.toggle('active', active);
    tab.hidden = !active;
  }
}

const tabs = Array.from(document.querySelectorAll('[data-tab]'));
tabs.forEach((tab, index) => {
  tab.addEventListener('click', () => switchTab(tab.dataset.tab));
  tab.addEventListener('keydown', event => {
    const step = clientState.locale === 'ar' ? -1 : 1;
    const offset = event.key === 'ArrowRight' ? step : event.key === 'ArrowLeft' ? -step : 0;
    if (offset) {event.preventDefault(); switchTab(tabs[(index + offset + tabs.length) % tabs.length].dataset.tab, true);}
    if (event.key === 'Home' || event.key === 'End') {
      event.preventDefault(); switchTab(tabs[event.key === 'Home' ? 0 : tabs.length - 1].dataset.tab, true);
    }
  });
});

function renderPhase(phase, job = {}) {
  clientState.phase = phase;
  element('statusBadge').textContent = (clientState.locale === 'ar' ? arabicStates[phase] : stateLabels[phase]) || phase;
  const resume = ['needs_info', 'awaiting_input'].includes(phase);
  element('runBtn').textContent = clientState.locale === 'ar' ? (resume ? 'استئناف المعالجة' : 'تشغيل المعالجة') : (resume ? 'Resume Pipeline' : 'Run Full Pipeline');
  for (const node of document.querySelectorAll('.step-item')) node.className = 'step-item';
  for (const step of job.completed_steps || []) element(step)?.classList.add('completed');
  if (job.current_step) element(job.current_step)?.classList.add('active');
  const start = job.started_at || job.created_at;
  const end = job.finished_at || Date.now() / 1000;
  if (start) element('elapsedTime').textContent = Math.max(0, end - start).toFixed(1) + 's';
}

element('runBtn').addEventListener('click', async () => {
  if (clientState.busy) return;
  if (clientState.jobId && ['needs_info', 'awaiting_input'].includes(clientState.phase)) {
    showQuestionnaireModal(clientState.questions);
    return;
  }
  if (!clientState.cv) {notice('Choose a CV file first.', true); element('cvFileInput').focus(); return;}
  const fields = {
    jd_text: element('jdTextInput').value, new_exp: element('newExpInput').value,
    provider: element('providerSelect').value, model: element('modelInput').value.trim(),
    base_url: element('baseUrlInput').disabled ? '' : element('baseUrlInput').value.trim(),
    tone: element('toneSelect').value, api_key: element('apiKeyInput').value,
    skip_research: element('skipResearchToggle').checked, generate_pdf: element('generatePdfToggle').checked,
    output_language: element('outputLanguageSelect').value, direction: element('directionSelect').value,
    target_pages: element('pagesInput').value, max_cv_words: element('wordsInput').value,
  };
  providerFormTouched = true;
  newJob();
  notice('');
  setBusy(true);
  renderPhase('queued');
  const epoch = clientState.epoch;
  const form = new FormData();
  form.append('cv_file', clientState.cv);
  if (clientState.jd) form.append('jd_file', clientState.jd);
  for (const cert of clientState.certs) form.append('certs', cert);
  for (const [key, value] of Object.entries(fields)) form.append(key, String(value));
  try {
    const reply = await requestJSON('/api/run', {method: 'POST', headers: {'Idempotency-Key': crypto.randomUUID()}, body: form});
    if (epoch !== clientState.epoch) return;
    clientState.jobId = reply.job_id;
    setJobContext(reply.job_context || {...fields, requires_api_key: Boolean(fields.api_key)});
    clientState.logSequence = 0;
    sessionStorage.setItem('cv-engine-job', reply.job_id);
    element('consoleOutput').textContent = 'Job accepted.\n';
    startPolling(reply.job_id);
  } catch (error) {
    if (epoch === clientState.epoch) {setBusy(false); notice(error.message, true); renderPhase('failed');}
  }
});
element('newJobBtn').addEventListener('click', () => {newJob(); notice('Choose materials for a new job.');});
element('retryStatusBtn').addEventListener('click', () => clientState.jobId && startPolling(clientState.jobId));

function startPolling(jobId) {
  stopPolling();
  const epoch = clientState.epoch;
  clientState.failures = 0;
  element('retryStatusBtn').hidden = true;
  const poll = async () => {
    if (jobId !== clientState.jobId || epoch !== clientState.epoch) return;
    const controller = new AbortController();
    clientState.pollController = controller;
    const timeout = setTimeout(() => controller.abort(), 15000);
    try {
      const query = new URLSearchParams({job_id: jobId, log_after: String(clientState.logSequence)});
      const job = await requestJSON(`/api/status?${query}`, {signal: controller.signal});
      if (jobId !== clientState.jobId || epoch !== clientState.epoch) return;
      if (job.state_revision && job.state_revision < clientState.stateRevision) return;
      clientState.stateRevision = job.state_revision || clientState.stateRevision;
      clientState.artifactRevision = job.artifact_revision || clientState.artifactRevision;
      setJobContext(job.job_context);
      clientState.failures = 0;
      if (job.logs) {
        const output = element('consoleOutput');
        output.textContent = (job.logs_reset ? '' : output.textContent) + '\n' + job.logs;
        output.textContent = output.textContent.slice(-60000);
        output.scrollTop = output.scrollHeight;
      }
      clientState.logSequence = job.log_sequence ?? clientState.logSequence;
      renderPhase(job.status, job);
      if (['needs_info', 'awaiting_input'].includes(job.status)) {
        setBusy(false);
        clientState.questions = job.questionnaire || [];
        showQuestionnaireModal(clientState.questions);
        return;
      }
      if (terminalStates.has(job.status)) {
        setBusy(false);
        if (job.error) notice(job.error, true);
        if (job.status !== 'failed' && job.status !== 'cancelled') await loadResults(jobId, epoch);
        return;
      }
      clientState.pollTimer = setTimeout(poll, 1000);
    } catch (error) {
      if (jobId !== clientState.jobId || epoch !== clientState.epoch) return;
      clientState.failures++;
      if (error.status === 404 || clientState.failures >= 4) {
        setBusy(false);
        notice(error.message + ' Use Reload job status to recover.', true);
        element('retryStatusBtn').hidden = false;
        if (error.status === 404) {sessionStorage.removeItem('cv-engine-job'); renderPhase('not_found');}
      } else {
        clientState.pollTimer = setTimeout(poll, Math.min(8000, 1000 * 2 ** clientState.failures));
      }
    } finally {clearTimeout(timeout);}
  };
  poll();
}

function addKeyword(container, keyword, className) {
  const tag = document.createElement('span');
  tag.className = className;
  tag.textContent = keyword;
  container.append(tag);
}

async function loadResults(jobId, epoch = clientState.epoch, keepEditor = false) {
  try {
    const reply = await requestJSON(`/api/results?${new URLSearchParams({job_id: jobId})}`);
    if (jobId !== clientState.jobId || epoch !== clientState.epoch) return;
    if (reply.artifact_revision && reply.artifact_revision < clientState.artifactRevision) return;
    clientState.artifactRevision = reply.artifact_revision || clientState.artifactRevision;
    setJobContext(reply.job_context);
    clientState.sourceRevision = reply.source_revision || '';
    clientState.claims = reply.claims || [];
    renderPhase(reply.status);
    element('resultsPanel').style.display = 'block';
    const insufficient = reply.coverage_report?.status === 'insufficient_terms';
    element('scoreBefore').textContent = insufficient ? 'Insufficient terms' : `${reply.ats_before || 0}%`;
    element('scoreAfter').textContent = insufficient ? 'Insufficient terms' : `${reply.ats_after || 0}%`;
    element('scoreDelta').textContent = insufficient ? '—' : `${((reply.ats_after || 0) - (reply.ats_before || 0)).toFixed(1)}%`;
    for (const [id, keywords, css] of [['matchedKeywords', reply.matched_keywords, 'kw-tag kw-matched'], ['missingKeywords', reply.missing_keywords, 'kw-tag kw-missing']]) {
      element(id).replaceChildren();
      (keywords || []).forEach(keyword => addKeyword(element(id), keyword, css));
    }
    element('coverageDetails').replaceChildren();
    for (const term of reply.coverage_report?.terms || []) {
      const entry = document.createElement('p');
      entry.textContent = `${term.term} · ${term.importance} · ${term.status}\nJD: ${term.jd_span}\nCV: ${term.cv_excerpt || 'Not evidenced; ability remains unknown.'}`;
      element('coverageDetails').append(entry);
    }
    if (!keepEditor && !clientState.editorDirty) {
      element('cvMarkdownEditor').value = reply.cv_markdown || reply.draft_markdown || '';
      clientState.editorVersion = {artifact_revision: reply.artifact_revision || 0,
                                  source_revision: reply.source_revision || '', draft_revision: reply.draft_revision || ''};
    }
    setDownloadAvailability(jobId, Boolean(reply.deliverables_available), Boolean(reply.pdf_available));
    element('gapAnalysisView').textContent = reply.gap_analysis || reply.roadmap_error || 'Roadmap unavailable for this draft.';
    setLink('downloadGapBtn', 'gap_analysis.md', Boolean(reply.deliverables_available && reply.gap_analysis));
    setLink('downloadAuditBtn', 'verification_report.md', reply.available_artifacts ? reply.available_artifacts.includes('verification_report.md') : Boolean(clientState.artifactRevision));
    setLink('downloadSourcesBtn', 'original_sources.json', Boolean(clientState.artifactRevision));
    setLink('downloadReviewBtn', 'evidence_reviews.json', Boolean(clientState.artifactRevision));
    element('retryRoadmapBtn').hidden = !reply.deliverables_available;
    element('researchView').textContent = JSON.stringify(reply.research?.sources || [], null, 2);
    renderAudit(reply.claims || []);
  } catch (error) {if (isCurrentJob(jobId, epoch)) {notice(error.message, true); setBusy(false);}}
}

function renderAudit(claims) {
  const tbody = element('auditTableBody');
  tbody.replaceChildren();
  claims.forEach((claim, index) => {
    const row = document.createElement('tr');
    for (const text of [claim.category, `Line ${claim.line_number || '?'}: ${claim.value}`, claim.status,
                        claim.reason || '', `${claim.source_match || 'No confirmed source'}\n${claim.source_location || ''}`]) {
      const cell = document.createElement('td');
      cell.textContent = text;
      cell.dir = 'auto';
      row.append(cell);
    }
    const action = document.createElement('td');
    const button = document.createElement('button');
    button.type = 'button'; button.className = 'btn btn-secondary btn-sm'; button.textContent = 'Review';
    button.addEventListener('click', () => openFactualReview(index));
    action.append(button); row.append(action); tbody.append(row);
  });
}

async function openFactualReview(index) {
  const jobId = clientState.jobId;
  const epoch = clientState.epoch;
  try {
    const review = await requestJSON(`/api/review?${new URLSearchParams({job_id: jobId})}`);
    if (jobId !== clientState.jobId || epoch !== clientState.epoch) return;
    const baseline = clientState.editorVersion;
    if (!baseline || ['artifact_revision', 'source_revision', 'draft_revision'].some(key => baseline[key] !== review[key])) {
      notice('Sources or draft changed. Copy your unsaved text, then replace the editor with the latest saved draft before factual review.', true);
      return;
    }
    clientState.review = review;
    clientState.claimIndex = index;
    const claim = review.claims[index];
    element('reviewClaim').textContent = `${claim.value}\n${claim.reason || claim.status}\nDraft line ${claim.line_number}`;
    const select = element('reviewSourceSelect');
    select.replaceChildren();
    for (const source of review.sources.filter(source => ['candidate_material', 'questionnaire_fact', 'correction'].includes(source.source_role))) {
      const option = document.createElement('option');
      option.value = source.record_id; option.textContent = `${source.source_file} · ${source.record_id}`;
      select.append(option);
    }
    if (claim.source_record_id) select.value = claim.source_record_id;
    if (!select.value && select.options.length) select.selectedIndex = 0;
    element('factualReviewPanel').hidden = false;
    updateReviewSource();
    element('reviewActionSelect').focus();
  } catch (error) {if (isCurrentJob(jobId, epoch)) notice(error.message, true);}
}

function updateReviewSource() {
  const source = clientState.review?.sources.find(source => source.record_id === element('reviewSourceSelect').value);
  element('reviewSource').textContent = source?.text || 'No candidate source selected.';
  element('reviewEvidenceInput').value = element('reviewActionSelect').value === 'ocr' ? source?.text || '' : '';
}
element('reviewSourceSelect').addEventListener('change', updateReviewSource);
element('reviewActionSelect').addEventListener('change', updateReviewSource);
element('submitReviewBtn').addEventListener('click', async () => {
  if (clientState.busy || !clientState.review) return;
  const action = element('reviewActionSelect').value;
  if (['ocr', 'evidence'].includes(action) && !element('reviewConfirmation').checked) {
    notice('Confirm that you checked the original document or confirmed the new fact with the client.', true); return;
  }
  const jobId = clientState.jobId, epoch = clientState.epoch;
  setBusy(true);
  setDownloadAvailability(jobId, false);
  const review = {
    action, expected_revision: clientState.review.artifact_revision,
    expected_source_revision: clientState.review.source_revision, claim_index: clientState.claimIndex,
    parent_record_id: element('reviewSourceSelect').value, text: element('reviewEvidenceInput').value,
    author: element('reviewAuthorInput').value || 'local operator',
    confirmation_method: action === 'ocr' ? 'checked_original' : action === 'evidence' ? 'client_confirmed' : 'draft_edit',
  };
  const markdown = element('cvMarkdownEditor').value;
  try {
    await postJSON('/api/review', {job_id: jobId, markdown, review});
    if (!isCurrentJob(jobId, epoch)) return;
    if (element('cvMarkdownEditor').value === markdown) clientState.editorDirty = false;
    element('factualReviewPanel').hidden = true;
    await loadResults(jobId, epoch);
    if (isCurrentJob(jobId, epoch)) notice('Factual change recorded and the complete CV reverified.');
  } catch (error) {
    if (!isCurrentJob(jobId, epoch)) return;
    await loadResults(jobId, epoch, true);
    if (isCurrentJob(jobId, epoch)) notice(error.message, true);
  } finally {if (isCurrentJob(jobId, epoch)) setBusy(false);}
});

function saveAnswers() {
  const answers = {};
  for (const answer of document.querySelectorAll('.q-answer')) answers[answer.dataset.field] = answer.value;
  clientState.answers.set(clientState.jobId, answers);
  return answers;
}

function showQuestionnaireModal(questions) {
  const list = element('questionnaireList');
  const saved = clientState.answers.get(clientState.jobId) || {};
  list.replaceChildren();
  (questions || []).forEach((question, index) => {
    const block = document.createElement('div'); block.className = 'question-item';
    const label = document.createElement('label'); label.className = 'question-title'; label.htmlFor = `answer-${index}`;
    label.textContent = question.label || question.field_name;
    const description = document.createElement('p'); description.className = 'question-desc'; description.id = `question-${index}`;
    description.textContent = question.question;
    const answer = document.createElement('textarea'); answer.className = 'q-answer'; answer.id = `answer-${index}`;
    answer.dataset.field = question.field_name; answer.value = saved[question.field_name] || '';
    answer.setAttribute('aria-describedby', description.id); answer.dir = 'auto';
    answer.addEventListener('input', saveAnswers); block.append(label, description, answer); list.append(block);
  });
  modalReturnFocus = document.activeElement;
  element('questionnaireError').textContent = '';
  renderJobCredentials();
  element('questionnaireModal').classList.add('open');
  document.querySelector('.app-container').inert = true;
  (list.querySelector('textarea') || element('closeQuestionnaireBtn')).focus();
}

function dismissQuestionnaire() {
  element('questionnaireModal').classList.remove('open');
  document.querySelector('.app-container').inert = false;
}

function closeQuestionnaire() {
  saveAnswers();
  dismissQuestionnaire();
  modalReturnFocus?.focus();
}
element('closeQuestionnaireBtn').addEventListener('click', closeQuestionnaire);
element('cancelQuestionnaireBtn').addEventListener('click', closeQuestionnaire);
element('questionnaireModal').addEventListener('keydown', event => {
  if (event.key === 'Escape') {event.preventDefault(); closeQuestionnaire();}
  if (event.key !== 'Tab') return;
  const nodes = Array.from(element('questionnaireModal').querySelectorAll('button:not(:disabled), textarea'));
  const first = nodes[0], last = nodes[nodes.length - 1];
  if (event.shiftKey && document.activeElement === first) {event.preventDefault(); last.focus();}
  if (!event.shiftKey && document.activeElement === last) {event.preventDefault(); first.focus();}
});

async function submitQuestionnaire() {
  if (clientState.busy) return;
  const jobId = clientState.jobId, epoch = clientState.epoch;
  const apiKey = jobCredential('resumeApiKeyInput');
  if (clientState.jobContext?.requires_api_key && !apiKey) {
    element('questionnaireError').textContent = 'Enter an API key for the original job provider and endpoint.';
    element('resumeApiKeyInput').focus();
    return;
  }
  setBusy(true);
  try {
    await postJSON('/api/submit-questionnaire', {job_id: jobId, answers: saveAnswers(), api_key: apiKey});
    if (!isCurrentJob(jobId, epoch)) return;
    element('resumeApiKeyInput').value = '';
    closeQuestionnaire(); startPolling(jobId);
  } catch (error) {if (isCurrentJob(jobId, epoch)) {element('questionnaireError').textContent = error.message; setBusy(false);}}
}
element('submitAnswersBtn').addEventListener('click', submitQuestionnaire);

async function reformatCV() {
  if (clientState.busy) return;
  setBusy(true);
  const jobId = clientState.jobId, epoch = clientState.epoch;
  const markdown = element('cvMarkdownEditor').value;
  setDownloadAvailability(jobId, false);
  setLink('downloadGapBtn', '', false);
  try {
    await postJSON('/api/reformat', {job_id: jobId, markdown, expected_version: clientState.editorVersion});
    if (!isCurrentJob(jobId, epoch)) return;
    if (element('cvMarkdownEditor').value === markdown) clientState.editorDirty = false;
    await loadResults(jobId, epoch);
    if (isCurrentJob(jobId, epoch)) notice('CV reverified and DOCX rebuilt. Regenerate the roadmap for this revision.');
  } catch (error) {
    if (jobId === clientState.jobId && epoch === clientState.epoch) {
      await loadResults(jobId, epoch, true);
      if (!isCurrentJob(jobId, epoch)) return;
      notice(error.message, true);
      if (error.code === 'EXECUTION_TIMEOUT') startPolling(jobId);
    }
  } finally {if (isCurrentJob(jobId, epoch)) setBusy(false);}
}
element('reformatBtn').addEventListener('click', reformatCV);
element('cvMarkdownEditor').addEventListener('input', () => {clientState.editorDirty = true;});
element('reloadDraftBtn').addEventListener('click', async () => {
  if (clientState.busy || !clientState.jobId) return;
  clientState.editorDirty = false;
  await loadResults(clientState.jobId);
});
element('retryRoadmapBtn').addEventListener('click', async () => {
  if (clientState.busy) return;
  const jobId = clientState.jobId, epoch = clientState.epoch;
  const apiKey = jobCredential('roadmapApiKeyInput');
  renderJobCredentials();
  if (clientState.jobContext?.requires_api_key && !apiKey) {
    notice('Enter an API key for the original job provider and endpoint.', true);
    element('roadmapApiKeyInput').focus();
    return;
  }
  setBusy(true);
  try {
    await postJSON('/api/retry-roadmap', {job_id: jobId, artifact_revision: clientState.artifactRevision, api_key: apiKey});
    if (!isCurrentJob(jobId, epoch)) return;
    element('roadmapApiKeyInput').value = '';
    startPolling(jobId);
  } catch (error) {if (isCurrentJob(jobId, epoch)) {notice(error.message, true); setBusy(false);}}
});

document.addEventListener('click', event => {
  if (event.target.closest('a[aria-disabled="true"]')) event.preventDefault();
});

requestJSON('/api/capabilities').then(capabilities => {
  if (capabilities.formats) for (const id of ['cvFileInput', 'jdFileInput', 'certFileInput']) element(id).accept = capabilities.formats.join(',');
  if (!providerFormTouched && !element('apiKeyInput').value && !element('modelInput').value && !element('baseUrlInput').value && capabilities.defaults?.provider) {
    if (element('providerSelect').value !== capabilities.defaults.provider) clearProviderCredentials();
    element('providerSelect').value = capabilities.defaults.provider;
    toggleCustomProviderFields();
    renderJobCredentials();
  }
  if (capabilities.pdf && !capabilities.pdf.available) {
    element('generatePdfToggle').checked = false;
    element('generatePdfToggle').disabled = true;
    element('pdfCapability').textContent = capabilities.pdf.reason || 'PDF conversion disabled. DOCX is available.';
  }
  clientState.capabilities = capabilities;
  element('deleteJobPanel').hidden = !capabilities.deletion_available;
  privacySummary();
}).catch(() => {element('pdfCapability').textContent = 'Server capabilities unavailable. Reload the page to check PDF support.';});

switchTab('tab-ats');
resetResults();
const previousJob = sessionStorage.getItem('cv-engine-job');
if (previousJob) {clientState.jobId = previousJob; startPolling(previousJob);}

const originalLabels = new Map();
const arabicLabels = {
  cvFileInput: 'السيرة الذاتية الأصلية', jdTextInput: 'الوصف الوظيفي المستهدف', certFileInput: 'الشهادات والاعتمادات',
  newExpInput: 'خبرات أو ملاحظات جديدة', providerSelect: 'مزود النموذج', toneSelect: 'أسلوب الكتابة',
  pagesInput: 'عدد الصفحات المستهدف', wordsInput: 'الحد الأقصى للكلمات', outputLanguageSelect: 'لغة المخرجات',
  directionSelect: 'اتجاه المستند', baseUrlInput: 'عنوان مزود الخدمة', modelInput: 'معرف النموذج', apiKeyInput: 'مفتاح الخدمة',
  reviewActionSelect: 'إجراء المراجعة', reviewSourceSelect: 'مصدر المرشح', reviewEvidenceInput: 'التصحيح أو الدليل المؤكد', reviewAuthorInput: 'اسم المراجع',
};
for (const label of document.querySelectorAll('label[for]')) originalLabels.set(label, label.textContent);
element('uiLanguageSelect').addEventListener('change', () => {
  clientState.locale = element('uiLanguageSelect').value;
  document.documentElement.lang = clientState.locale;
  document.documentElement.dir = clientState.locale === 'ar' ? 'rtl' : 'ltr';
  for (const [label, original] of originalLabels) label.textContent = clientState.locale === 'ar' ? arabicLabels[label.htmlFor] || original : original;
  element('stopEngineBtn').textContent = clientState.locale === 'ar' ? 'إيقاف المحرك' : 'Stop engine';
  renderPhase(clientState.phase);
});

function privacySummary() {
  const retention = clientState.capabilities?.retention_days || 0;
  element('privacySummary').textContent = `Local single-operator storage. CV text, notes, certificates, answers and necessary OCR images go to ${element('providerSelect').value}. ${retention ? `Inactive jobs expire after ${retention} days.` : 'Files remain until you delete the job.'} Research uses only a configured company page. Keys are held in memory. Unsent answers and edits stay in this tab's memory; reload discards them.`;
}
element('providerSelect').addEventListener('change', privacySummary);
element('confirmJobDeletion').addEventListener('change', () => {element('deleteJobBtn').disabled = !element('confirmJobDeletion').checked;});
element('deleteJobBtn').addEventListener('click', async () => {
  if (!element('confirmJobDeletion').checked || clientState.busy) return;
  const jobId = clientState.jobId, epoch = clientState.epoch;
  setBusy(true);
  try {
    await postJSON('/api/delete-job', {job_id: jobId});
    if (!isCurrentJob(jobId, epoch)) return;
    newJob();
    element('confirmJobDeletion').checked = false;
    element('deleteJobBtn').disabled = true;
    notice('Job files deleted. Its previous links no longer work.');
  } catch (error) {if (isCurrentJob(jobId, epoch)) {notice(error.message, true); setBusy(false);}}
});

element('stopEngineBtn').addEventListener('click', async () => {
  const button = element('stopEngineBtn');
  button.disabled = true;
  try {
    await postJSON('/api/shutdown', {});
  } catch (error) {
    notice(error.message, true);
    button.disabled = false;
    return;
  }
  stopPolling();
  clientState.epoch++;
  setBusy(true);
  for (const id of ['newJobBtn', 'retryStatusBtn', 'deleteJobBtn', 'reloadDraftBtn']) element(id).disabled = true;
  clearProviderCredentials();
  renderPhase('stopping');
  notice('Stopping the engine. Saved jobs and original materials remain in the local job store.');
  for (let attempt = 0; attempt < 20; attempt++) {
    await new Promise(resolve => setTimeout(resolve, 250));
    try {
      await fetch('/health', {signal: AbortSignal.timeout(1000)});
    } catch {
      renderPhase('stopped');
      notice('The engine is no longer reachable. Open start.cmd to restart; your saved jobs remain available.');
      return;
    }
  }
  notice('Shutdown was requested. Keep the terminal open until cleanup finishes.');
});
