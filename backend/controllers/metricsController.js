/**
 * controllers/metricsController.js
 * GET /api/metrics          → global totals (all sessions)
 * GET /api/metrics/sessions → per-session breakdown
 */
import { getTriageMetrics, getSessionMetrics } from "../services/mongoService.js";

/** GET /api/metrics — Grand totals across all sessions */
export async function getDashboardMetrics(req, res) {
  const metrics = await getTriageMetrics();
  const { total_inspections, triage_counts, human_review_counts, override_rate_pct } = metrics;

  const auto_clear_pct = total_inspections > 0
    ? parseFloat(((triage_counts.GREEN / total_inspections) * 100).toFixed(1)) : 0;
  const escalation_pct = total_inspections > 0
    ? parseFloat(((triage_counts.RED / total_inspections) * 100).toFixed(1)) : 0;

  return res.status(200).json({
    generated_at: new Date().toISOString(),
    total_inspections,
    triage_counts,
    human_review_counts,
    derived: {
      auto_clear_pct,
      human_review_pct: total_inspections > 0
        ? parseFloat((((triage_counts.YELLOW + triage_counts.RED) / total_inspections) * 100).toFixed(1)) : 0,
      escalation_pct,
      override_rate_pct,
    },
  });
}

/**
 * GET /api/metrics/sessions — Per-session breakdown via MongoDB aggregation.
 * Returns array sorted newest-first, each row:
 * { sessionId, label, createdAt, total, green, yellow, red, pending, benign, defect }
 */
export async function getSessionBreakdown(req, res) {
  const rows = await getSessionMetrics();
  return res.status(200).json(rows);
}
