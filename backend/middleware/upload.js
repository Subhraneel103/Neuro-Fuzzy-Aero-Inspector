/**
 * middleware/upload.js
 * Neuro-Fuzzy Aero-Inspector — Multer Upload Middleware
 *
 * Configures multer for:
 *   - Single image uploads (.jpg, .png)
 *   - ZIP batch uploads (.zip)
 */

import multer from "multer";
import path from "path";
import fs from "fs";
import { fileURLToPath } from "url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const UPLOADS_DIR = path.join(__dirname, "..", "uploads");
fs.mkdirSync(UPLOADS_DIR, { recursive: true });

// ─── Disk Storage (images persist for later retrieval) ─────────────────────────
const storage = multer.diskStorage({
  destination: (_req, _file, cb) => cb(null, UPLOADS_DIR),
  filename: (_req, file, cb) => {
    const ext = path.extname(file.originalname).toLowerCase();
    const uniqueName = `${Date.now()}-${Math.round(Math.random() * 1e6)}${ext}`;
    cb(null, uniqueName);
  },
});

// ─── File-type Filters ─────────────────────────────────────────────────────────
const imageFilter = (_req, file, cb) => {
  const allowed = [".jpg", ".jpeg", ".png", ".bmp", ".tiff"];
  const ext = path.extname(file.originalname).toLowerCase();
  if (allowed.includes(ext)) {
    cb(null, true);
  } else {
    cb(
      Object.assign(new Error(`Unsupported image type: ${ext}. Allowed: ${allowed.join(", ")}`), {
        statusCode: 415,
      }),
      false
    );
  }
};

const zipFilter = (_req, file, cb) => {
  const ext = path.extname(file.originalname).toLowerCase();
  const mime = file.mimetype;
  if (ext === ".zip" || mime === "application/zip" || mime === "application/x-zip-compressed") {
    cb(null, true);
  } else {
    cb(
      Object.assign(new Error(`Expected a .zip file, received: ${ext || mime}`), {
        statusCode: 415,
      }),
      false
    );
  }
};

// ─── Exported Middleware ───────────────────────────────────────────────────────
/**
 * Single image upload (max 25 MB).
 * Accepts field name "file" OR "image" so it works regardless of what the
 * client / Postman / frontend sends.
 * After this middleware runs, the file is available at req.file (normalised below).
 */
export const uploadSingleImage = (req, res, next) => {
  multer({
    storage,
    fileFilter: imageFilter,
    limits: { fileSize: 25 * 1024 * 1024 },
  }).fields([
    { name: "file",  maxCount: 1 },
    { name: "image", maxCount: 1 },
  ])(req, res, (err) => {
    if (err) return next(Object.assign(err, { statusCode: err.statusCode || 400 }));
    // Normalise: always expose as req.file regardless of field name used
    if (!req.file) {
      req.file = req.files?.file?.[0] || req.files?.image?.[0] || null;
    }
    next();
  });
};

/** ZIP batch upload (max 200 MB) */
export const uploadZip = multer({
  storage,
  fileFilter: zipFilter,
  limits: { fileSize: 200 * 1024 * 1024 },
}).single("file");

