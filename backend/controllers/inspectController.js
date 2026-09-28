/**
 * controllers/inspectController.js
 * Neuro-Fuzzy Aero-Inspector — Upload & Inspection Controller
 *
 * Handles:
 *  POST /api/inspect/single  → Single image upload → ML inference → MongoDB
 *  POST /api/inspect/batch   → ZIP upload → extract → parallel ML → MongoDB
 *
 * BOTH endpoints require a `session_id` field in the multipart body.
 * The frontend generates this via POST /api/sessions before uploading.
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
} from "../services/mongoService.js";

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

function cleanupDir(dirPath) {
  fs.rm(dirPath, { recursive: true, force: true }, (err) => {
    if (err) console.warn(`[Cleanup] Could not remove temp dir ${dirPath}:`, err.message);
  });
}

/**
 * Maps a triage band to an initial human_review_status.
 *  GREEN  → "Benign"   Auto-cleared by the FIS
 *  YELLOW → "Pending"  Mechanic must review
 *  RED    → "Defect"   Immediately escalated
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
export async function inspectSingle(req, res) {
  if (!req.file) {
    return res.status(400).json({ error: "No image file uploaded. Use field name 'file'." });
  }

  const { aircraft_id: aircraftId = "TAIL-UNKNOWN", session_id: sessionId } = req.body;

  if (!sessionId) {
    return res.status(400).json({
      error: "Missing required field: session_id. Call POST /api/sessions first.",
    });
  }

  const imagePath = req.file.path;

  try {
    // 1. Run ML inference via Python bridge
    const mlResult = await runInference(imagePath, aircraftId);

    // 2. stable filename used as the DB inspection key
    const stableId = path.basename(imagePath);

    const record = {
      session_id:          sessionId,
      batch_id:            "single",
      inspection_id:       stableId,
      image_path:          imagePath,
      triage_band:         mlResult.triage_band,
      severity_score:      mlResult.severity_score,
      cnn_confidence:      mlResult.cnn_confidence,
      texture_variance:    mlResult.texture_variance,
      aircraft_id:         mlResult.aircraft_id || aircraftId,
      inference_ms:        mlResult.inference_ms,
      human_review_status: resolveReviewStatus(mlResult.triage_band),
    };

    // 3. Persist to MongoDB
    await saveInspection(record);

    // 4. Respond
    return res.status(201).json({
      message:             "Inspection complete",
      inspection_id:       stableId,
      session_id:          sessionId,
      batch_id:            "single",
      triage_band:         mlResult.triage_band,
      severity_score:      mlResult.severity_score,
      cnn_confidence:      mlResult.cnn_confidence,
      texture_variance:    mlResult.texture_variance,
      inference_ms:        mlResult.inference_ms,
      action:              mlResult.action,
      human_review_status: record.human_review_status,
    });
  } catch (err) {
    console.error("[inspectSingle] Error:", err.message);
    const status = err.response?.status || 502;
    throw Object.assign(err, { statusCode: status });
  }
}

// ─── POST /api/inspect/batch ──────────────────────────────────────────────────
export async function inspectBatch(req, res) {
  if (!req.file) {
    return res.status(400).json({ error: "No ZIP file uploaded. Use field name 'file'." });
  }

  const { aircraft_id: aircraftId = "TAIL-UNKNOWN", session_id: sessionId } = req.body;

  if (!sessionId) {
    return res.status(400).json({
      error: "Missing required field: session_id. Call POST /api/sessions first.",
    });
  }

  const concurrency = Math.min(parseInt(req.body.concurrency, 10) || 3, 10);
  const batchId = uuidv4();
  // Persistent folder so images are servable as thumbnails
  const extractDir = path.join(UPLOADS_DIR, "batches", batchId);

  try {
    // 1. Extract ZIP
    fs.mkdirSync(extractDir, { recursive: true });
    const zip = new AdmZip(req.file.path);
    zip.extractAllTo(extractDir, /* overwrite */ true);

    // 2. Collect valid image paths
    const allFiles = getAllFiles(extractDir);
    const imagePaths = allFiles.filter((f) => isValidImageFile(f));

    if (imagePaths.length === 0) {
      cleanupDir(extractDir);
      return res.status(400).json({
        error: "No valid images found in ZIP. Supported: .jpg, .jpeg, .png, .bmp, .tiff",
      });
    }

    console.log(`[inspectBatch] session=${sessionId} batch=${batchId} | images=${imagePaths.length} | concurrency=${concurrency}`);

    // 3. Process images in parallel chunks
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
    for (const r of results) counts[r.triage_band] = (counts[r.triage_band] || 0) + 1;

    const total = results.length;
    const summary = {
      total_images: total,
      green_count:  counts.GREEN,
      yellow_count: counts.YELLOW,
      red_count:    counts.RED,
      auto_clear_pct:   total > 0 ? parseFloat(((counts.GREEN / total) * 100).toFixed(1)) : 0,
      human_review_pct: total > 0 ? parseFloat((((counts.YELLOW + counts.RED) / total) * 100).toFixed(1)) : 0,
      error_count:  errors.length,
    };

    // 5. Persist all results to MongoDB
    const savePromises = results.map((r) =>
      saveInspection({
        session_id:          sessionId,
        batch_id:            batchId,
        image_path:          r.source_path || r.image_path,
        triage_band:         r.triage_band,
        severity_score:      r.severity_score,
        cnn_confidence:      r.cnn_confidence,
        texture_variance:    r.texture_variance,
        aircraft_id:         r.aircraft_id || aircraftId,
        inference_ms:        r.inference_ms,
        human_review_status: resolveReviewStatus(r.triage_band),
      }).catch((err) =>
        console.error(`[MongoDB] Failed to save inspection in batch ${batchId}:`, err.message)
      )
    );

    await Promise.allSettled(savePromises);

    // 6. Delete the uploaded ZIP; keep extracted images for thumbnail serving
    if (req.file?.path) fs.rm(req.file.path, { force: true }, () => {});

    // 7. Respond
    return res.status(201).json({
      message:    "Batch inspection complete",
      batch_id:   batchId,
      session_id: sessionId,
      summary,
      results: results.map((r) => {
        const filename = path.basename(r.source_path || r.image_path);
        return {
          image_path:       filename,
          preview_url:      `/uploads/batches/${batchId}/${filename}`,
          triage_band:      r.triage_band,
          severity_score:   r.severity_score,
          cnn_confidence:   r.cnn_confidence,
          texture_variance: r.texture_variance,
          inference_ms:     r.inference_ms,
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

// ─── Utility ──────────────────────────────────────────────────────────────────
function getAllFiles(dirPath, fileList = []) {
  const entries = fs.readdirSync(dirPath, { withFileTypes: true });
  for (const entry of entries) {
    const fullPath = path.join(dirPath, entry.name);
    if (entry.isDirectory()) getAllFiles(fullPath, fileList);
    else fileList.push(fullPath);
  }
  return fileList;
}
