/**
 * controllers/triageController.js
 * Neuro-Fuzzy Aero-Inspector — Human-in-the-Loop Triage Override Controller
 */
import { getInspection, updateHumanReviewStatus } from "../services/mongoService.js";

export async function overrideTriage(req, res) {
  const { id: inspectionId } = req.params;
  const { batch_id: batchId, status, reviewer_note: reviewerNote } = req.body;

  if (!batchId)   return res.status(400).json({ error: "Missing required body field: batch_id" });
  if (!status)    return res.status(400).json({ error: "Missing required body field: status" });
  if (!["Benign", "Defect"].includes(status)) {
    return res.status(400).json({ error: `Invalid status '${status}'. Allowed: Benign | Defect` });
  }

  const existing = await getInspection(batchId, inspectionId);
  if (!existing) {
    return res.status(404).json({
      error: `Inspection not found: batch_id='${batchId}', inspection_id='${inspectionId}'`,
    });
  }

  if (existing.triage_band === "GREEN") {
    return res.status(409).json({
      error: "Cannot override a GREEN (auto-cleared) inspection. No human review required.",
    });
  }

  const updated = await updateHumanReviewStatus(batchId, inspectionId, status, reviewerNote);

  return res.status(200).json({
    message:         `Inspection ${inspectionId} updated to '${status}'.`,
    inspection_id:   inspectionId,
    batch_id:        batchId,
    triage_band:     existing.triage_band,
    previous_status: existing.human_review_status,
    new_status:      status,
    reviewer_note:   reviewerNote || null,
    reviewed_at:     updated?.reviewed_at || new Date().toISOString(),
  });
}
