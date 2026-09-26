/**
 * routes/metricsRoutes.js
 * Neuro-Fuzzy Aero-Inspector — Dashboard Metrics Routes
 *
 * GET /api/metrics  → getDashboardMetrics
 */

import { Router } from "express";
import { getDashboardMetrics } from "../controllers/metricsController.js";

const router = Router();

/**
 * GET /api/metrics
 *
 * Returns aggregate triage statistics for the dashboard:
 *   total_inspections, triage_counts (GREEN/YELLOW/RED),
 *   human_review_counts (Pending/Benign/Defect), derived % stats
 */
router.get("/", getDashboardMetrics);

export default router;
