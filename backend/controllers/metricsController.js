/**
 * controllers/metricsController.js
 * Neuro-Fuzzy Aero-Inspector — Dashboard Metrics Controller
 *
 * GET /api/metrics — Returns aggregate triage statistics for the dashboard
 */

import { getTriageMetrics } from "../services/dynamoService.js";

/**
 * GET /api/metrics
 *
 * Returns:
 *   total_inspections  Number
 *   triage_counts      { GREEN, YELLOW, RED }
 *   human_review_counts { Pending, Benign, Defect }
 *   override_rate_pct  Number  — % of inspections that received a human override
 */
export async function getDashboardMetrics(req, res) {
  const metrics = await getTriageMetrics();

  const { total_inspections, triage_counts, human_review_counts, override_rate_pct } = metrics;

  // Compute additional derived stats for the dashboard
  const auto_clear_pct =
    total_inspections > 0
      ? parseFloat(((triage_counts.GREEN / total_inspections) * 100).toFixed(1))
      : 0;

  const escalation_pct =
    total_inspections > 0
      ? parseFloat(((triage_counts.RED / total_inspections) * 100).toFixed(1))
      : 0;

  return res.status(200).json({
    generated_at: new Date().toISOString(),
    total_inspections,
    triage_counts,
    human_review_counts,
    derived: {
      auto_clear_pct,
      human_review_pct: total_inspections > 0
        ? parseFloat((((triage_counts.YELLOW + triage_counts.RED) / total_inspections) * 100).toFixed(1))
        : 0,
      escalation_pct,
      override_rate_pct,
    },
  });
}
