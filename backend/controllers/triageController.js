/**
 * controllers/triageController.js
 * Neuro-Fuzzy Aero-Inspector — Human-in-the-Loop Triage Override Controller
 *
 * PATCH /api/triage/:id/override
 *   Updates human_review_status for a YELLOW-flagged inspection
 */

import {
  getInspection,
  updateHumanReviewStatus,
} from "../services/dynamoService.js";

/**
 * PATCH /api/triage/:id/override
 *
 * URL Param:
 *   :id  — inspection_id (UUID)
 *
 * Body (JSON):
 *   batch_id       String  (required) — "single" or UUID
 *   status         String  (required) — "Benign" | "Defect"
 *   reviewer_note  String  (optional) — free-text mechanic note
 */
export async function overrideTriage(req, res) {
  const { id: inspectionId } = req.params;
  const { batch_id: batchId, status, reviewer_note: reviewerNote } = req.body;

  // ── Validation ──────────────────────────────────────────────────────────────
  if (!batchId) {
    return res.status(400).json({ error: "Missing required body field: batch_id" });
  }
  if (!status) {
    return res.status(400).json({ error: "Missing required body field: status" });
  }
  if (!["Benign", "Defect"].includes(status)) {
    return res.status(400).json({
      error: `Invalid status '${status}'. Allowed: Benign | Defect`,
    });
  }

  // ── Fetch existing record ────────────────────────────────────────────────────
  const existing = await getInspection(batchId, inspectionId);
  if (!existing) {
    return res.status(404).json({
      error: `Inspection not found: batch_id='${batchId}', inspection_id='${inspectionId}'`,
    });
  }

  // ── Business Rule: Only YELLOW items require human review ────────────────────
  // RED items are escalated immediately; GREEN are auto-cleared.
  // Allow override of any triage_band but warn if not YELLOW.
  if (existing.triage_band === "GREEN") {
    return res.status(409).json({
      error: "Cannot override a GREEN (auto-cleared) inspection. No human review required.",
    });
  }

  // ── Perform Update ────────────────────────────────────────────────────────────
  const updated = await updateHumanReviewStatus(batchId, inspectionId, status, reviewerNote);

  return res.status(200).json({
    message: `Inspection ${inspectionId} human review status updated to '${status}'.`,
    inspection_id: inspectionId,
    batch_id: batchId,
    triage_band: existing.triage_band,
    previous_status: existing.human_review_status,
    new_status: status,
    reviewer_note: reviewerNote || null,
    reviewed_at: updated?.reviewed_at || new Date().toISOString(),
  });
}
