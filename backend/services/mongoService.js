/**
 * backend/services/mongoService.js
 * Neuro-Fuzzy Aero-Inspector — MongoDB/Mongoose Service Layer
 *
 * Drop-in replacement for dynamoService.js.
 * Exports the exact same function signatures so no controllers need changing.
 *
 * NEW: all save functions accept session_id as part of params.
 * NEW: getTriageMetrics() returns global totals.
 * NEW: getSessionMetrics() returns per-session breakdown via aggregation.
 */

import path from "path";
import { Inspection } from "../models/Inspection.js";
import { Session } from "../models/Session.js";

// ─── Sessions ─────────────────────────────────────────────────────────────────

/**
 * Create a new Session document and return it.
 * The label is auto-numbered based on total sessions in the DB.
 */
export async function createSession(sessionId) {
  const count = await Session.countDocuments();
  const label = `Session #${count + 1}`;
  const session = await Session.create({ sessionId, label });
  console.log(`[MongoDB] 🆕 Session created: ${sessionId} — "${label}"`);
  return session;
}

export async function getSession(sessionId) {
  return Session.findOne({ sessionId }).lean();
}

export async function listSessions() {
  return Session.find().sort({ createdAt: -1 }).lean();
}

// ─── Inspections — Save ───────────────────────────────────────────────────────

/**
 * Save (upsert) a single inspection record.
 * Uses batchId + inspectionId as the unique key to prevent duplicates.
 */
export async function saveInspection(params) {
  const inspectionId = path.basename(params.image_path); // stable filename key

  const doc = {
    sessionId: params.session_id || "default",
    batchId: params.batch_id,
    inspectionId,
    imagePath: params.image_path,
    aircraftId: params.aircraft_id || "UNKNOWN",
    triageBand: params.triage_band,
    severityScore: params.severity_score,
    cnnConfidence: params.cnn_confidence,
    textureVariance: params.texture_variance,
    inferenceMs: params.inference_ms ?? null,
    humanReviewStatus: params.human_review_status || "Pending",
  };

  await Inspection.findOneAndUpdate(
    { batchId: params.batch_id, inspectionId },
    { $set: doc },
    { upsert: true, new: true }
  );

  console.log(
    `[MongoDB] ✍  Saved → session="${doc.sessionId}" batch="${doc.batchId}" id="${inspectionId}" triage=${doc.triageBand}`
  );
}

/**
 * Save batch summary — stored as a special inspection record with
 * inspectionId="BATCH_SUMMARY" so the query pattern stays consistent.
 */
export async function saveBatchSummary(batchId, summary, batchSize) {
  // We store the summary directly on the batch's inspection documents.
  // No separate collection needed — metrics are derived via aggregation.
  // This is a no-op stub kept for API compatibility.
  return;
}

// ─── Inspections — Read ───────────────────────────────────────────────────────

export async function getInspection(batchId, inspectionId) {
  const doc = await Inspection.findOne({ batchId, inspectionId }).lean();
  if (!doc) return null;
  // Normalise to the snake_case shape the rest of the codebase expects
  return _toSnake(doc);
}

export async function getInspectionsByBatch(batchId) {
  const docs = await Inspection.find({ batchId }).lean();
  return docs.map(_toSnake);
}

export async function getInspectionsBySession(sessionId) {
  const docs = await Inspection.find({ sessionId }).lean();
  return docs.map(_toSnake);
}

// ─── Inspections — Update ─────────────────────────────────────────────────────

export async function updateHumanReviewStatus(batchId, inspectionId, status, reviewerNote) {
  const valid = ["Pending", "Benign", "Defect"];
  if (!valid.includes(status)) {
    const err = new Error(`Invalid status '${status}'. Must be one of: ${valid.join(", ")}`);
    err.statusCode = 400;
    throw err;
  }

  const update = { humanReviewStatus: status, reviewedAt: new Date() };
  if (reviewerNote) update.reviewerNote = reviewerNote;

  const doc = await Inspection.findOneAndUpdate(
    { batchId, inspectionId },
    { $set: update },
    { new: true }
  ).lean();

  if (!doc) {
    const err = new Error(`Item not found: batch_id='${batchId}', inspection_id='${inspectionId}'`);
    err.statusCode = 404;
    throw err;
  }

  return _toSnake(doc);
}

// ─── Metrics — Global (all sessions) ─────────────────────────────────────────

export async function getTriageMetrics() {
  const agg = await Inspection.aggregate([
    {
      $group: {
        _id: null,
        total: { $sum: 1 },
        green:   { $sum: { $cond: [{ $eq: ["$triageBand", "GREEN"]  }, 1, 0] } },
        yellow:  { $sum: { $cond: [{ $eq: ["$triageBand", "YELLOW"] }, 1, 0] } },
        red:     { $sum: { $cond: [{ $eq: ["$triageBand", "RED"]    }, 1, 0] } },
        pending: { $sum: { $cond: [{ $eq: ["$humanReviewStatus", "Pending"] }, 1, 0] } },
        benign:  { $sum: { $cond: [{ $eq: ["$humanReviewStatus", "Benign"]  }, 1, 0] } },
        defect:  { $sum: { $cond: [{ $eq: ["$humanReviewStatus", "Defect"]  }, 1, 0] } },
      },
    },
  ]);

  const r = agg[0] ?? { total: 0, green: 0, yellow: 0, red: 0, pending: 0, benign: 0, defect: 0 };
  const reviewed = r.benign + r.defect;

  return {
    total_inspections: r.total,
    triage_counts:       { GREEN: r.green, YELLOW: r.yellow, RED: r.red },
    human_review_counts: { Pending: r.pending, Benign: r.benign, Defect: r.defect },
    override_rate_pct:   r.total > 0 ? parseFloat(((reviewed / r.total) * 100).toFixed(1)) : 0,
  };
}

// ─── Metrics — Per-session breakdown ──────────────────────────────────────────

/**
 * Returns an array of session rows sorted newest-first.
 * Each row: { sessionId, label, createdAt, total, green, yellow, red, pending, benign, defect }
 */
export async function getSessionMetrics() {
  const agg = await Inspection.aggregate([
    {
      $group: {
        _id: "$sessionId",
        total:   { $sum: 1 },
        green:   { $sum: { $cond: [{ $eq: ["$triageBand", "GREEN"]  }, 1, 0] } },
        yellow:  { $sum: { $cond: [{ $eq: ["$triageBand", "YELLOW"] }, 1, 0] } },
        red:     { $sum: { $cond: [{ $eq: ["$triageBand", "RED"]    }, 1, 0] } },
        pending: { $sum: { $cond: [{ $eq: ["$humanReviewStatus", "Pending"] }, 1, 0] } },
        benign:  { $sum: { $cond: [{ $eq: ["$humanReviewStatus", "Benign"]  }, 1, 0] } },
        defect:  { $sum: { $cond: [{ $eq: ["$humanReviewStatus", "Defect"]  }, 1, 0] } },
        firstUpload: { $min: "$createdAt" },
      },
    },
    { $sort: { firstUpload: -1 } },
    // Join with Sessions to get the human-readable label
    {
      $lookup: {
        from: "sessions",
        localField: "_id",
        foreignField: "sessionId",
        as: "sessionDoc",
      },
    },
    {
      $project: {
        _id: 0,
        sessionId:   "$_id",
        label:       { $ifNull: [{ $arrayElemAt: ["$sessionDoc.label", 0] }, "$_id"] },
        createdAt:   "$firstUpload",
        total: 1, green: 1, yellow: 1, red: 1,
        pending: 1, benign: 1, defect: 1,
      },
    },
  ]);

  return agg;
}

// ─── Internal helper ──────────────────────────────────────────────────────────

/** Convert camelCase Mongoose doc back to the snake_case shape the controllers use */
function _toSnake(doc) {
  if (!doc) return null;
  return {
    session_id:           doc.sessionId,
    batch_id:             doc.batchId,
    inspection_id:        doc.inspectionId,
    image_path:           doc.imagePath,
    aircraft_id:          doc.aircraftId,
    triage_band:          doc.triageBand,
    severity_score:       doc.severityScore,
    cnn_confidence:       doc.cnnConfidence,
    texture_variance:     doc.textureVariance,
    inference_ms:         doc.inferenceMs,
    human_review_status:  doc.humanReviewStatus,
    reviewed_at:          doc.reviewedAt?.toISOString(),
    reviewer_note:        doc.reviewerNote,
    created_at:           doc.createdAt?.toISOString(),
  };
}

// ─── Debug (dev only) ─────────────────────────────────────────────────────────

export async function _debugGetStore() {
  return Inspection.find().lean();
}
