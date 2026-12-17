'use strict';

async function requestJSON(url, options = {}) {
  if (options.method && !['GET', 'HEAD'].includes(options.method.toUpperCase())) {
    const headers = new Headers(options.headers);
    headers.set('X-CV-Engine-Token', document.querySelector('meta[name="cv-engine-token"]').content);
    options = {...options, headers};
  }
  const response = await fetch(url, options);
  let payload;
  try {
    payload = await response.json();
  } catch {
    throw new Error('The server returned an unreadable response. Retry or reopen this job.');
  }
  if (!response.ok) {
    const error = new Error(payload.error || `Request failed (${response.status}).`);
    error.status = response.status;
    error.code = payload.code;
    error.payload = payload;
    throw error;
  }
  return payload;
}

function postJSON(url, payload) {
  return requestJSON(url, {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload),
  });
}
