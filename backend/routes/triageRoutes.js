/**
 * routes/triageRoutes.js
 * Neuro-Fuzzy Aero-Inspector — Triage / Human Review Routes
 *
 * PATCH /api/triage/:id/override  → overrideTriage
 */

import { Router } from "express";
import { overrideTriage } from "../controllers/triageController.js";

const router = Router();

/**
 * PATCH /api/triage/:id/override
 *
 * URL Param:
 *   :id  — inspection_id (UUID)
 *
 * Body (application/json):
 *   {
 *     "batch_id":      "single" | "<uuid>",   // required
 *     "status":        "Benign" | "Defect",   // required
 *     "reviewer_note": "crack on rib 3"       // optional
 *   }
 *
 * Response 200:
 *   { inspection_id, batch_id, triage_band, previous_status, new_status, reviewed_at }
 */
router.patch("/:id/override", overrideTriage);

export default router;
