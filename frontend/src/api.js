import axios from 'axios';

const api = axios.create({
  baseURL: '/api',
  timeout: 120_000,
});

/* ── Sessions ── */
export async function createSession() {
  const { data } = await api.post('/sessions');
  return data; // { session_id, label, created_at }
}

export async function fetchSessions() {
  const { data } = await api.get('/sessions');
  return data;
}

/* ── Inspect ── */
export async function inspectSingle(formData, onUploadProgress) {
  const { data } = await api.post('/inspect/single', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
    onUploadProgress,
  });
  return data;
}

export async function inspectBatch(formData, onUploadProgress) {
  const { data } = await api.post('/inspect/batch', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
    onUploadProgress,
  });
  return data;
}

/* ── Triage override ── */
export async function overrideTriage(inspectionId, batchId, status, reviewerNote = '') {
  const { data } = await api.patch(`/triage/${encodeURIComponent(inspectionId)}/override`, {
    batch_id: batchId,
    status,
    reviewer_note: reviewerNote,
  });
  return data;
}

/* ── Metrics ── */
export async function fetchMetrics() {
  const { data } = await api.get('/metrics');
  return data;
}

export async function fetchSessionMetrics() {
  const { data } = await api.get('/metrics/sessions');
  return data;
}

/* ── Debug ── */
export async function fetchDebugDb() {
  const { data } = await api.get('/inspect/debug-db');
  return data;
}
