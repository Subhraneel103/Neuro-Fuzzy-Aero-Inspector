/**
 * routes/metricsRoutes.js
 * GET /api/metrics          → global totals
 * GET /api/metrics/sessions → per-session breakdown
 */
import { Router } from "express";
import { getDashboardMetrics, getSessionBreakdown } from "../controllers/metricsController.js";

const router = Router();

router.get("/", getDashboardMetrics);
router.get("/sessions", getSessionBreakdown);

export default router;
