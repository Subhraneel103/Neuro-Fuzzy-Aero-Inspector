/**
 * controllers/inspectController.js
 * Neuro-Fuzzy Aero-Inspector — Upload & Inspection Controller
 *
 * Handles:
 *  POST /api/inspect/single  → Single image upload → ML inference → DynamoDB
 *  POST /api/inspect/batch   → ZIP upload → extract → parallel ML → DynamoDB
 */

import path from "path";
import fs from "fs";
import { fileURLToPath } from "url";
import { v4 as uuidv4 } from "uuid";
import AdmZip from "adm-zip";

import { runInference } from "../utils/pythonBridge.js";
import {
  saveInspection,
  saveBatchSummary,
} from "../services/dynamoService.js";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// ─── Constants ────────────────────────────────────────────────────────────────
const UPLOADS_DIR = path.join(__dirname, "..", "uploads");
const TEMP_DIR = path.join(__dirname, "..", "uploads", "tmp");
const VALID_IMAGE_EXTENSIONS = new Set([".jpg", ".jpeg", ".png", ".bmp", ".tiff"]);

// Ensure directories exist at startup
fs.mkdirSync(UPLOADS_DIR, { recursive: true });
fs.mkdirSync(TEMP_DIR, { recursive: true });

// ─── Helpers ──────────────────────────────────────────────────────────────────
function isValidImageFile(filename) {
  return VALID_IMAGE_EXTENSIONS.has(path.extname(filename).toLowerCase());
}

/**
 * Cleans up a temporary extraction directory after processing.
 * Non-fatal — logs error and continues if removal fails.
 */
function cleanupDir(dirPath) {
  fs.rm(dirPath, { recursive: true, force: true }, (err) => {
    if (err) console.warn(`[Cleanup] Could not remove temp dir ${dirPath}:`, err.message);
  });
}

/**
 * Maps a triage band to an initial human_review_status.
 *
 *  GREEN  → "Benign"   Auto-cleared by the FIS — no human action needed.
 *  YELLOW → "Pending"  Ambiguous material signature — mechanic must review.
 *  RED    → "Defect"   Critical defect confirmed by high CNN + high texture —
 *                       immediately escalated, no review queue required.
 *
 * @param {"GREEN"|"YELLOW"|"RED"} triageBand
 * @returns {"Benign"|"Pending"|"Defect"}
 */
function resolveReviewStatus(triageBand) {
  switch (triageBand) {
    case "GREEN":  return "Benign";
    case "RED":    return "Defect";
    case "YELLOW":
    default:       return "Pending";
  }
}

// ─── POST /api/inspect/single ─────────────────────────────────────────────────
/**
 * Accepts a single .jpg/.png image, runs ML inference, persists to DynamoDB.
 *
 * Expected multipart fields:
 *   file        — image file (required)
 *   aircraft_id — tail number string (optional, default "TAIL-UNKNOWN")
 */
export async function inspectSingle(req, res) {
  if (!req.file) {
    return res.status(400).json({ error: "No image file uploaded. Use field name 'file'." });
  }

  const { aircraft_id: aircraftId = "TAIL-UNKNOWN" } = req.body;
  const imagePath = req.file.path; // Absolute path saved by multer

  try {
    // 1. Run ML inference via Python bridge
    const mlResult = await runInference(imagePath, aircraftId);

    // 2. Build DynamoDB record
    //
    // In mock mode dynamoService uses path.basename(image_path) as the
    // stable inspection_id so you always know the key up front.
    // In real DynamoDB mode the UUID is used as the sort key.
    const inspectionId = uuidv4();              // UUID for real DynamoDB
    const stableId     = path.basename(imagePath); // filename for mock DB
    const effectiveId  = process.env.USE_DYNAMO_LOCAL === "true" ? stableId : inspectionId;

    const record = {
      batch_id: "single",
      inspection_id: inspectionId,   // mock saveInspection ignores this and uses filename
      image_path: imagePath,
      triage_band: mlResult.triage_band,
      severity_score: mlResult.severity_score,
      cnn_confidence: mlResult.cnn_confidence,
      texture_variance: mlResult.texture_variance,
      aircraft_id: mlResult.aircraft_id || aircraftId,
      inference_ms: mlResult.inference_ms,
      human_review_status: resolveReviewStatus(mlResult.triage_band),
    };

    // 3. Save to DynamoDB
    await saveInspection(record);

    // 4. Respond — return the effectiveId the DB actually stored so Postman
    //    can immediately use it in PATCH /api/triage/:id/override
    return res.status(201).json({
      message: "Inspection complete",
      inspection_id: effectiveId,   // filename in mock mode, UUID in real mode
      batch_id: "single",
      triage_band: mlResult.triage_band,
      severity_score: mlResult.severity_score,
      cnn_confidence: mlResult.cnn_confidence,
      texture_variance: mlResult.texture_variance,
      inference_ms: mlResult.inference_ms,
      action: mlResult.action,
      human_review_status: record.human_review_status,
      _debug: process.env.NODE_ENV !== "production" ? {
        hint: `PATCH /api/triage/${effectiveId}/override  body: { "batch_id": "single", "status": "Benign" | "Defect" }`,
      } : undefined,
    });
  } catch (err) {
    console.error("[inspectSingle] Error:", err.message);
    // Surface specific Python/network errors with a meaningful status
    const status = err.response?.status || 502;
    throw Object.assign(err, { statusCode: status });
  }
}

// ─── POST /api/inspect/batch ──────────────────────────────────────────────────
/**
 * Accepts a .zip file of images.
 * Extracts to a temp directory, runs ML inference on each image
 * (in configurable parallel batches), aggregates results, and saves to DynamoDB.
 *
 * Expected multipart fields:
 *   file        — .zip file (required)
 *   aircraft_id — tail number string (optional)
 *   concurrency — max parallel inference calls (optional, default 3)
 */
export async function inspectBatch(req, res) {
  if (!req.file) {
    return res.status(400).json({ error: "No ZIP file uploaded. Use field name 'file'." });
  }

  const { aircraft_id: aircraftId = "TAIL-UNKNOWN" } = req.body;
  const concurrency = Math.min(parseInt(req.body.concurrency, 10) || 3, 10); // Cap at 10
  const batchId = uuidv4();
  // Use a persistent folder under uploads/ so images can be served statically
  // for thumbnail previews in the frontend. NOT cleaned up after response.
  const extractDir = path.join(UPLOADS_DIR, "batches", batchId);

  try {
    // 1. Extract ZIP to temp directory
    fs.mkdirSync(extractDir, { recursive: true });
    const zip = new AdmZip(req.file.path);
    zip.extractAllTo(extractDir, /* overwrite */ true);

    // 2. Collect all valid image paths (recursive)
    const allFiles = getAllFiles(extractDir);
    const imagePaths = allFiles.filter((f) => isValidImageFile(f));

    if (imagePaths.length === 0) {
      cleanupDir(extractDir); // empty zip — safe to clean up
      return res.status(400).json({
        error: "No valid images found in ZIP. Supported: .jpg, .jpeg, .png, .bmp, .tiff",
      });
    }

    console.log(`[inspectBatch] batch_id=${batchId} | images=${imagePaths.length} | concurrency=${concurrency}`);

    // 3. Process images in parallel batches
    const results = [];
    const errors = [];

    for (let i = 0; i < imagePaths.length; i += concurrency) {
      const chunk = imagePaths.slice(i, i + concurrency);
      const settled = await Promise.allSettled(
        chunk.map((imgPath) => runInference(imgPath, aircraftId))
      );

      for (let j = 0; j < settled.length; j++) {
        const outcome = settled[j];
        const imgPath = chunk[j];

        if (outcome.status === "fulfilled") {
          results.push({ ...outcome.value, source_path: imgPath });
        } else {
          console.error(`[inspectBatch] Failed on ${imgPath}:`, outcome.reason?.message);
          errors.push({ image_path: imgPath, error: outcome.reason?.message || "Unknown error" });
        }
      }
    }

    // 4. Aggregate triage counts
    const counts = { GREEN: 0, YELLOW: 0, RED: 0 };
    for (const r of results) {
      counts[r.triage_band] = (counts[r.triage_band] || 0) + 1;
    }
    const total = results.length;
    const summary = {
      total_images: total,
      green_count: counts.GREEN,
      yellow_count: counts.YELLOW,
      red_count: counts.RED,
      auto_clear_pct: total > 0 ? parseFloat(((counts.GREEN / total) * 100).toFixed(1)) : 0,
      human_review_pct:
        total > 0
          ? parseFloat((((counts.YELLOW + counts.RED) / total) * 100).toFixed(1))
          : 0,
      error_count: errors.length,
    };

    // 5. Persist all results to DynamoDB (fire-and-forget style, non-blocking)
    const savePromises = results.map((r) => {
      const inspectionId = uuidv4();
      return saveInspection({
        batch_id: batchId,
        inspection_id: inspectionId,
        image_path: r.source_path || r.image_path,
        triage_band: r.triage_band,
        severity_score: r.severity_score,
        cnn_confidence: r.cnn_confidence,
        texture_variance: r.texture_variance,
        aircraft_id: r.aircraft_id || aircraftId,
        inference_ms: r.inference_ms,
        human_review_status: resolveReviewStatus(r.triage_band),
      }).catch((err) =>
        console.error(`[DynamoDB] Failed to save inspection in batch ${batchId}:`, err.message)
      );
    });

    // Save batch summary record
    savePromises.push(saveBatchSummary(batchId, summary, total));
    await Promise.allSettled(savePromises);

    // 6. Batch images are kept in uploads/batches/{batchId}/ so the frontend
    //    can fetch them as thumbnails via /uploads/batches/{batchId}/{filename}.
    //    The ZIP upload itself (req.file) can be cleaned up immediately.
    if (req.file?.path) {
      fs.rm(req.file.path, { force: true }, () => {});
    }

    // 7. Respond with aggregated summary + per-image results
    return res.status(201).json({
      message: "Batch inspection complete",
      batch_id: batchId,
      summary,
      results: results.map((r) => {
        const filename = path.basename(r.source_path || r.image_path);
        return {
          image_path: filename,
          // Served by Express static: GET /uploads/batches/{batchId}/{filename}
          preview_url: `/uploads/batches/${batchId}/${filename}`,
          triage_band: r.triage_band,
          severity_score: r.severity_score,
          cnn_confidence: r.cnn_confidence,
          texture_variance: r.texture_variance,
          inference_ms: r.inference_ms,
        };
      }),
      errors,
    });
  } catch (err) {
    cleanupDir(extractDir);
    console.error("[inspectBatch] Error:", err.message);
    throw err;
  }
}

// ─── Utility: Recursively collect all files ────────────────────────────────────
function getAllFiles(dirPath, fileList = []) {
  const entries = fs.readdirSync(dirPath, { withFileTypes: true });
  for (const entry of entries) {
    const fullPath = path.join(dirPath, entry.name);
    if (entry.isDirectory()) {
      getAllFiles(fullPath, fileList);
    } else {
      fileList.push(fullPath);
    }
  }
  return fileList;
}
