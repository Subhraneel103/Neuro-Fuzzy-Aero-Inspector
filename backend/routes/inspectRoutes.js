/**
 * routes/inspectRoutes.js
 * Neuro-Fuzzy Aero-Inspector — Inspection Routes
 *
 * POST /api/inspect/single       → inspectSingle
 * POST /api/inspect/batch        → inspectBatch
 * GET  /api/inspect/debug-db     → dump in-memory store (dev only)
 */

import { Router } from "express";
import { uploadSingleImage, uploadZip } from "../middleware/upload.js";
import { inspectSingle, inspectBatch } from "../controllers/inspectController.js";
import { _debugGetStore } from "../services/dynamoService.js";

const router = Router();

/**
 * POST /api/inspect/single
 *
 * Accepts multipart/form-data:
 *   file        : image file (.jpg | .png | .bmp | .tiff)
 *   aircraft_id : (optional) tail number string
 *
 * Response 201:
 *   { inspection_id, batch_id, triage_band, severity_score, cnn_confidence, ... }
 */
router.post("/single", (req, res, next) => {
  uploadSingleImage(req, res, (err) => {
    if (err) return next(Object.assign(err, { statusCode: err.statusCode || 400 }));
    next();
  });
}, inspectSingle);

/**
 * POST /api/inspect/batch
 *
 * Accepts multipart/form-data:
 *   file        : .zip archive of images
 *   aircraft_id : (optional) tail number string
 *   concurrency : (optional, default 3) parallel workers
 *
 * Response 201:
 *   { batch_id, summary: { total, green_count, ... }, results: [...] }
 */
router.post("/batch", (req, res, next) => {
  uploadZip(req, res, (err) => {
    if (err) return next(Object.assign(err, { statusCode: err.statusCode || 400 }));
    next();
  });
}, inspectBatch);

/**
 * GET /api/inspect/debug-db
 *
 * DEV ONLY — Returns the full contents of the in-memory mock store.
 * Use this in Postman to find the exact batch_id and inspection_id
 * values you need for the PATCH /api/triage/:id/override request.
 *
 * Example response:
 *  [
 *    { batch_id: "single", inspection_id: "crack_01.jpg", triage_band: "RED", ... },
 *    ...
 *  ]
 *
 * Disabled in production (returns 403).
 */
router.get("/debug-db", (req, res) => {
  if (process.env.NODE_ENV === "production") {
    return res.status(403).json({ error: "Debug endpoint disabled in production." });
  }

  const store = _debugGetStore();
  return res.status(200).json({
    note: "In-memory mock DB contents. Resets on every server restart.",
    record_count: store.length,
    tip: "Use batch_id + inspection_id from any record below as PATCH /api/triage/:inspection_id/override body.",
    records: store,
  });
});

export default router;
