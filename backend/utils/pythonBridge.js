/**
 * utils/pythonBridge.js
 * Neuro-Fuzzy Aero-Inspector — Python ML Bridge
 *
 * Supports THREE modes, selected via PYTHON_BRIDGE_MODE env var:
 *
 *  "mock"    → No Python needed. Returns a simulated ML result after a
 *              1-second delay. Use this for frontend / backend dev when
 *              the Python stack is not running.
 *
 *  "http"    → Calls the running FastAPI server (api/main.py) over HTTP.
 *              Recommended once `python run_api.py` is running on port 8000.
 *
 *  "process" → Spawns pipeline/inference.py as a child process and reads
 *              JSON from stdout. For fully offline / edge deployments.
 */

import { spawn } from "child_process";
import path from "path";
import axios from "axios";
import FormData from "form-data";
import fs from "fs";

// ─── Shared Config ─────────────────────────────────────────────────────────────
const BRIDGE_MODE = process.env.PYTHON_BRIDGE_MODE || "mock";
const PYTHON_API_URL = process.env.PYTHON_API_URL || "http://localhost:8000";
const PYTHON_EXEC = process.env.PYTHON_EXECUTABLE || "python";
const PROJECT_ROOT = process.env.PROJECT_ROOT || path.resolve("../");
const INFERENCE_SCRIPT = path.join(PROJECT_ROOT, "pipeline", "inference.py");

// ─── Timeout (ms) for HTTP / process modes ────────────────────────────────────
const TIMEOUT_MS = 60_000;

// ─── Mock Mode: simulated ML result (no Python, no network) ──────────────────
/**
 * Returns a fake but realistic InferenceResult after a 1-second simulated
 * inference delay. The triage band cycles deterministically based on the
 * image filename so repeated requests produce varied, testable output.
 *
 * Band distribution mirrors real-world expectations:
 *   ~60% GREEN, ~30% YELLOW, ~10% RED
 *
 * @param {string} imagePath
 * @param {string} aircraftId
 * @returns {Promise<InferenceResult>}
 */
async function runViaMock(imagePath, aircraftId = "TAIL-MOCK") {
  // Simulate 1-second inference latency
  await new Promise((resolve) => setTimeout(resolve, 1000));

  // Deterministic variation keyed on the filename so the same image always
  // returns the same band — handy for repeatable frontend testing.
  const filename = path.basename(imagePath);
  const charSum = [...filename].reduce((acc, c) => acc + c.charCodeAt(0), 0);
  const bucket  = charSum % 10; // 0-9

  let triage_band, severity_score, cnn_confidence, texture_variance, action;

  if (bucket <= 5) {
    // 60% → GREEN
    triage_band     = "GREEN";
    severity_score  = parseFloat((10 + (charSum % 19)).toFixed(2));   // 10-28
    cnn_confidence  = parseFloat((0.12 + (charSum % 20) / 100).toFixed(4)); // 0.12-0.31
    texture_variance= parseFloat((0.05 + (charSum % 10) / 100).toFixed(4)); // 0.05-0.14
    action = "Auto-cleared. No manual inspection required.";
  } else if (bucket <= 8) {
    // 30% → YELLOW
    triage_band     = "YELLOW";
    severity_score  = parseFloat((30 + (charSum % 39)).toFixed(2));   // 30-68
    cnn_confidence  = parseFloat((0.55 + (charSum % 30) / 100).toFixed(4)); // 0.55-0.84
    texture_variance= parseFloat((0.15 + (charSum % 20) / 100).toFixed(4)); // 0.15-0.34
    action = "Flagged for human mechanic review (material ambiguity).";
  } else {
    // 10% → RED
    triage_band     = "RED";
    severity_score  = parseFloat((70 + (charSum % 30)).toFixed(2));   // 70-99
    cnn_confidence  = parseFloat((0.85 + (charSum % 14) / 100).toFixed(4)); // 0.85-0.98
    texture_variance= parseFloat((0.55 + (charSum % 40) / 100).toFixed(4)); // 0.55-0.94
    action = "CRITICAL ESCALATION — Ground aircraft for non-destructive testing.";
  }

  console.log(`[PythonBridge] 🤖 MOCK mode → ${filename} → ${triage_band} (score=${severity_score})`);

  return {
    image_path:       imagePath,
    triage_band,
    severity_score,
    cnn_confidence,
    texture_variance,
    inference_ms:     1000,
    aircraft_id:      aircraftId,
    action,
  };
}

// ─── HTTP Mode: POST image bytes to FastAPI /inspect ──────────────────────────
/**
 * Calls the running FastAPI server with the image as multipart/form-data.
 * Returns a normalised result object.
 *
 * @param {string} imagePath - Absolute path to the image file on disk.
 * @param {string} [aircraftId="TAIL-UNKNOWN"] - Optional aircraft tail ID.
 * @returns {Promise<InferenceResult>}
 */
async function runViaHttp(imagePath, aircraftId = "TAIL-UNKNOWN") {
  const form = new FormData();
  form.append("file", fs.createReadStream(imagePath), {
    filename: path.basename(imagePath),
    contentType: imagePath.toLowerCase().endsWith(".png") ? "image/png" : "image/jpeg",
  });
  form.append("aircraft_id", aircraftId);
  form.append("include_overlay", "false"); // Keep response lean; frontend can request separately

  const response = await axios.post(`${PYTHON_API_URL}/inspect`, form, {
    headers: form.getHeaders(),
    timeout: TIMEOUT_MS,
    maxContentLength: Infinity,
    maxBodyLength: Infinity,
  });

  const d = response.data;

  // Normalise FastAPI response → canonical InferenceResult shape
  return {
    image_path: imagePath,
    triage_band: d.triage_label,           // GREEN | YELLOW | RED
    severity_score: d.severity_score,
    cnn_confidence: d.cnn_confidence,
    texture_variance: d.texture_variance,
    inference_ms: d.inference_ms,
    aircraft_id: d.aircraft_id || aircraftId,
    action: d.action || null,
  };
}

// ─── Process Mode: spawn pipeline/inference.py --image <path> ─────────────────
/**
 * Spawns pipeline/inference.py as a child process.
 * The script prints a JSON object to stdout when run with --image.
 *
 * @param {string} imagePath - Absolute path to the image file on disk.
 * @returns {Promise<InferenceResult>}
 */
function runViaProcess(imagePath) {
  return new Promise((resolve, reject) => {
    const args = ["ml/pipeline/inference.py", "--image", imagePath, "--no-overlay"];
    const proc = spawn(PYTHON_EXEC, args, {
      cwd: PROJECT_ROOT,
      env: { ...process.env },
      timeout: TIMEOUT_MS,
    });

    let stdout = "";
    let stderr = "";

    proc.stdout.on("data", (chunk) => { stdout += chunk.toString(); });
    proc.stderr.on("data", (chunk) => { stderr += chunk.toString(); });

    proc.on("error", (err) => {
      reject(new Error(`Failed to spawn Python process: ${err.message}`));
    });

    proc.on("close", (code) => {
      if (code !== 0) {
        return reject(
          new Error(`Python inference exited with code ${code}. stderr: ${stderr.slice(0, 500)}`)
        );
      }

      try {
        // inference.py prints JSON to stdout via print(json.dumps(result, indent=2))
        const parsed = JSON.parse(stdout.trim());

        resolve({
          image_path: parsed.image_path || imagePath,
          triage_band: parsed.triage_label,       // GREEN | YELLOW | RED
          severity_score: parsed.severity_score,
          cnn_confidence: parsed.cnn_confidence,
          texture_variance: parsed.texture_variance,
          inference_ms: parsed.inference_ms || null,
          aircraft_id: "TAIL-UNKNOWN",
          action: null,
        });
      } catch {
        reject(new Error(`Failed to parse Python output as JSON. stdout: ${stdout.slice(0, 500)}`));
      }
    });
  });
}

// ─── Public API ───────────────────────────────────────────────────────────────
/**
 * @typedef {Object} InferenceResult
 * @property {string} image_path
 * @property {"GREEN"|"YELLOW"|"RED"} triage_band
 * @property {number} severity_score
 * @property {number} cnn_confidence
 * @property {number} texture_variance
 * @property {number|null} inference_ms
 * @property {string} aircraft_id
 * @property {string|null} action
 */

/**
 * Run ML inference on a single image.
 * Automatically selects HTTP vs. process mode from env.
 *
 * @param {string} imagePath - Absolute path to the image.
 * @param {string} [aircraftId] - Optional aircraft tail ID (HTTP mode only).
 * @returns {Promise<InferenceResult>}
 */
export async function runInference(imagePath, aircraftId) {
  switch (BRIDGE_MODE) {
    case "mock":
      return runViaMock(imagePath, aircraftId);

    case "process":
      console.log(`[PythonBridge] ⚙️  Process mode → ${path.basename(imagePath)}`);
      return runViaProcess(imagePath);

    case "http":
    default:
      console.log(`[PythonBridge] 🌐 HTTP mode → ${PYTHON_API_URL}/inspect (${path.basename(imagePath)})`);
      return runViaHttp(imagePath, aircraftId);
  }
}
