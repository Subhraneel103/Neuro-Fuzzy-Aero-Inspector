/**
 * services/dynamoService.js
 * Neuro-Fuzzy Aero-Inspector — AWS DynamoDB Service Layer
 *
 * Automatically switches between two backends based on USE_DYNAMO_LOCAL:
 *
 *  USE_DYNAMO_LOCAL=true  → Pure in-memory JavaScript store (no AWS SDK,
 *                           no Docker, no network). Perfect for dev/frontend work.
 *
 *  USE_DYNAMO_LOCAL=false → Real AWS DynamoDB via SDK v3. Set proper
 *                           AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY in .env.
 *
 * Table schema (both modes):
 * ─────────────────────────────────────────────────────────────────────────────
 *  PK  : batch_id       String  — "single" for individual uploads, UUID for zips
 *  SK  : inspection_id  String  — image filename in mock mode (e.g. "crack_01.jpg")
 *                                 UUID in real DynamoDB mode
 *                                 "BATCH_SUMMARY" for batch header records
 *
 *  Attributes:
 *    image_path          String
 *    triage_band         String   GREEN | YELLOW | RED
 *    severity_score      Number
 *    cnn_confidence      Number
 *    texture_variance    Number
 *    human_review_status String   Pending | Benign | Defect
 *    aircraft_id         String
 *    inference_ms        Number
 *    created_at          String   ISO-8601
 *    batch_size          Number   (batch summary records only)
 *    batch_summary       Map      (batch summary records only)
 */

// ─── Decide which backend to use ──────────────────────────────────────────────
const USE_MOCK = process.env.USE_DYNAMO_LOCAL === "true";

// ═══════════════════════════════════════════════════════════════════════════════
//  IN-MEMORY MOCK BACKEND
//  A plain JS array that acts as the DynamoDB table.
//  Data is ephemeral — it resets every time the server restarts.
//  Sufficient for local development and frontend integration work.
// ═══════════════════════════════════════════════════════════════════════════════

/** @type {Array<Object>} — in-memory "table" rows */
const _store = [];

if (USE_MOCK) {
  console.log("[DynamoDB] 🧪 MOCK mode active — using in-memory store (data resets on restart)");
}

// ─── Mock helpers ─────────────────────────────────────────────────────────────
function _findItem(batchId, inspectionId) {
  return _store.find(
    (r) => r.batch_id === batchId && r.inspection_id === inspectionId
  );
}

// ─── Mock implementations ──────────────────────────────────────────────────────

import path from "path";

function _mockSaveInspection(params) {
  // In mock mode, use the image filename as the inspection_id so it is
  // stable, predictable, and human-readable — no UUID lookups needed in Postman.
  // e.g. image_path "/uploads/crack_01.jpg"  →  inspection_id "crack_01.jpg"
  const stableId = path.basename(params.image_path);

  // Prevent duplicate entries if the same file is uploaded twice in one session
  const existingIdx = _store.findIndex(
    (r) => r.batch_id === params.batch_id && r.inspection_id === stableId
  );

  const record = {
    batch_id:            params.batch_id,
    inspection_id:       stableId,          // ← filename, not UUID
    image_path:          params.image_path,
    triage_band:         params.triage_band,
    severity_score:      params.severity_score,
    cnn_confidence:      params.cnn_confidence,
    texture_variance:    params.texture_variance,
    aircraft_id:         params.aircraft_id || "UNKNOWN",
    inference_ms:        params.inference_ms ?? null,
    human_review_status: params.human_review_status || "Pending",
    created_at:          new Date().toISOString(),
  };

  if (existingIdx !== -1) {
    // Overwrite existing entry (re-upload of same file)
    _store[existingIdx] = record;
  } else {
    _store.push(record);
  }

  console.log(`[MockDB] ✍  Saved → batch_id="${record.batch_id}" inspection_id="${stableId}" triage=${record.triage_band}`);
  return Promise.resolve();
}

function _mockSaveBatchSummary(batchId, summary, batchSize) {
  _store.push({
    batch_id:      batchId,
    inspection_id: "BATCH_SUMMARY",
    batch_size:    batchSize,
    batch_summary: summary,
    created_at:    new Date().toISOString(),
  });
  return Promise.resolve();
}

function _mockGetInspection(batchId, inspectionId) {
  return Promise.resolve(_findItem(batchId, inspectionId) || null);
}

function _mockGetInspectionsByBatch(batchId) {
  return Promise.resolve(_store.filter((r) => r.batch_id === batchId));
}

function _mockUpdateHumanReviewStatus(batchId, inspectionId, status, reviewerNote) {
  const validStatuses = ["Pending", "Benign", "Defect"];
  if (!validStatuses.includes(status)) {
    return Promise.reject(
      new Error(`Invalid human_review_status: '${status}'. Must be one of: ${validStatuses.join(", ")}`)
    );
  }

  const item = _findItem(batchId, inspectionId);
  if (!item) {
    const err = new Error(`Item not found: batch_id='${batchId}', inspection_id='${inspectionId}'`);
    err.statusCode = 404;
    return Promise.reject(err);
  }

  item.human_review_status = status;
  item.reviewed_at         = new Date().toISOString();
  if (reviewerNote) item.reviewer_note = reviewerNote;

  return Promise.resolve({ ...item });
}

function _mockGetTriageMetrics() {
  // Exclude batch summary pseudo-records
  const items = _store.filter((r) => r.inspection_id !== "BATCH_SUMMARY");

  const triage_counts        = { GREEN: 0, YELLOW: 0, RED: 0 };
  const human_review_counts  = { Pending: 0, Benign: 0, Defect: 0 };

  for (const item of items) {
    if (item.triage_band)         triage_counts[item.triage_band]               = (triage_counts[item.triage_band]               || 0) + 1;
    if (item.human_review_status) human_review_counts[item.human_review_status] = (human_review_counts[item.human_review_status] || 0) + 1;
  }

  const total    = items.length;
  const reviewed = human_review_counts.Benign + human_review_counts.Defect;

  return Promise.resolve({
    total_inspections:    total,
    triage_counts,
    human_review_counts,
    override_rate_pct:    total > 0 ? parseFloat(((reviewed / total) * 100).toFixed(1)) : 0,
  });
}

// ─── Debug helper: dump the in-memory store (dev only) ─────────────────────────
export function _debugGetStore() {
  return [..._store];
}

// ═══════════════════════════════════════════════════════════════════════════════
//  REAL AWS DYNAMODB BACKEND (SDK v3)
// ═══════════════════════════════════════════════════════════════════════════════

let dynamo = null;
const TABLE = process.env.DYNAMODB_TABLE || "Inspections";

/**
 * Lazily initialise the DynamoDB Document Client so the SDK is never imported
 * when running in mock mode (avoids "invalid credentials" errors on startup).
 */
async function getClient() {
  if (dynamo) return dynamo;

  const { DynamoDBClient }       = await import("@aws-sdk/client-dynamodb");
  const { DynamoDBDocumentClient } = await import("@aws-sdk/lib-dynamodb");

  const config = { region: process.env.AWS_REGION || "us-east-1" };
  console.log(`[DynamoDB] ☁️  Connecting to AWS region: ${config.region}, table: ${TABLE}`);

  const rawClient = new DynamoDBClient(config);
  dynamo = DynamoDBDocumentClient.from(rawClient, {
    marshallOptions: { removeUndefinedValues: true, convertEmptyValues: false },
  });
  return dynamo;
}

async function _realSaveInspection(params) {
  const { PutCommand } = await import("@aws-sdk/lib-dynamodb");
  const client = await getClient();
  await client.send(new PutCommand({
    TableName: TABLE,
    Item: {
      batch_id:            params.batch_id,
      inspection_id:       params.inspection_id,
      image_path:          params.image_path,
      triage_band:         params.triage_band,
      severity_score:      params.severity_score,
      cnn_confidence:      params.cnn_confidence,
      texture_variance:    params.texture_variance,
      aircraft_id:         params.aircraft_id || "UNKNOWN",
      inference_ms:        params.inference_ms ?? null,
      human_review_status: params.human_review_status || "Pending",
      created_at:          new Date().toISOString(),
    },
  }));
}

async function _realSaveBatchSummary(batchId, summary, batchSize) {
  const { PutCommand } = await import("@aws-sdk/lib-dynamodb");
  const client = await getClient();
  await client.send(new PutCommand({
    TableName: TABLE,
    Item: {
      batch_id:      batchId,
      inspection_id: "BATCH_SUMMARY",
      batch_size:    batchSize,
      batch_summary: summary,
      created_at:    new Date().toISOString(),
    },
  }));
}

async function _realGetInspection(batchId, inspectionId) {
  const { GetCommand } = await import("@aws-sdk/lib-dynamodb");
  const client = await getClient();
  const result = await client.send(new GetCommand({
    TableName: TABLE,
    Key: { batch_id: batchId, inspection_id: inspectionId },
  }));
  return result.Item || null;
}

async function _realGetInspectionsByBatch(batchId) {
  const { QueryCommand } = await import("@aws-sdk/lib-dynamodb");
  const client = await getClient();
  const result = await client.send(new QueryCommand({
    TableName: TABLE,
    KeyConditionExpression: "batch_id = :bid",
    ExpressionAttributeValues: { ":bid": batchId },
  }));
  return result.Items || [];
}

async function _realUpdateHumanReviewStatus(batchId, inspectionId, status, reviewerNote) {
  const validStatuses = ["Pending", "Benign", "Defect"];
  if (!validStatuses.includes(status)) {
    throw new Error(`Invalid human_review_status: '${status}'. Must be one of: ${validStatuses.join(", ")}`);
  }

  const { UpdateCommand } = await import("@aws-sdk/lib-dynamodb");
  const client = await getClient();
  const result = await client.send(new UpdateCommand({
    TableName: TABLE,
    Key: { batch_id: batchId, inspection_id: inspectionId },
    UpdateExpression:
      "SET human_review_status = :s, reviewed_at = :t" +
      (reviewerNote ? ", reviewer_note = :n" : ""),
    ExpressionAttributeValues: {
      ":s": status,
      ":t": new Date().toISOString(),
      ...(reviewerNote && { ":n": reviewerNote }),
    },
    ConditionExpression: "attribute_exists(inspection_id)",
    ReturnValues: "ALL_NEW",
  }));
  return result.Attributes;
}

async function _realGetTriageMetrics() {
  const { ScanCommand } = await import("@aws-sdk/lib-dynamodb");
  const client = await getClient();
  const result = await client.send(new ScanCommand({
    TableName: TABLE,
    FilterExpression: "inspection_id <> :summary",
    ExpressionAttributeValues: { ":summary": "BATCH_SUMMARY" },
    ProjectionExpression: "triage_band, human_review_status, batch_id, created_at",
  }));

  const items = result.Items || [];
  const triage_counts       = { GREEN: 0, YELLOW: 0, RED: 0 };
  const human_review_counts = { Pending: 0, Benign: 0, Defect: 0 };

  for (const item of items) {
    if (item.triage_band)         triage_counts[item.triage_band]               = (triage_counts[item.triage_band]               || 0) + 1;
    if (item.human_review_status) human_review_counts[item.human_review_status] = (human_review_counts[item.human_review_status] || 0) + 1;
  }

  const total    = items.length;
  const reviewed = human_review_counts.Benign + human_review_counts.Defect;

  return {
    total_inspections:    total,
    triage_counts,
    human_review_counts,
    override_rate_pct:    total > 0 ? parseFloat(((reviewed / total) * 100).toFixed(1)) : 0,
  };
}

// ═══════════════════════════════════════════════════════════════════════════════
//  PUBLIC API — transparently routes to mock or real backend
// ═══════════════════════════════════════════════════════════════════════════════

export const saveInspection          = USE_MOCK ? _mockSaveInspection          : _realSaveInspection;
export const saveBatchSummary        = USE_MOCK ? _mockSaveBatchSummary        : _realSaveBatchSummary;
export const getInspection           = USE_MOCK ? _mockGetInspection           : _realGetInspection;
export const getInspectionsByBatch   = USE_MOCK ? _mockGetInspectionsByBatch   : _realGetInspectionsByBatch;
export const updateHumanReviewStatus = USE_MOCK ? _mockUpdateHumanReviewStatus : _realUpdateHumanReviewStatus;
export const getTriageMetrics        = USE_MOCK ? _mockGetTriageMetrics        : _realGetTriageMetrics;
