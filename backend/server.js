/**
 * server.js
 * Neuro-Fuzzy Aero-Inspector — Express 5 Entry Point
 *
 * Connects to MongoDB Atlas, then starts the API gateway.
 */

import "dotenv/config";
import express from "express";
import cors from "cors";
import helmet from "helmet";
import morgan from "morgan";
import path from "path";
import mongoose from "mongoose";
import { fileURLToPath } from "url";

// ─── Route Imports ────────────────────────────────────────────────────────────
import inspectRoutes  from "./routes/inspectRoutes.js";
import triageRoutes   from "./routes/triageRoutes.js";
import metricsRoutes  from "./routes/metricsRoutes.js";
import sessionRoutes  from "./routes/sessionRoutes.js";

// ─── ESM __dirname shim ───────────────────────────────────────────────────────
const __filename = fileURLToPath(import.meta.url);
const __dirname  = path.dirname(__filename);

// ─── App Initialisation ───────────────────────────────────────────────────────
const app  = express();
const PORT = process.env.PORT || 3001;

// ─── Security & Logging Middleware ────────────────────────────────────────────
app.use(helmet());
app.use(morgan(process.env.NODE_ENV === "production" ? "combined" : "dev"));

// ─── CORS ─────────────────────────────────────────────────────────────────────
const allowedOrigins  = (process.env.CORS_ORIGINS || "http://localhost:3000")
  .split(",").map((o) => o.trim());
const IS_DEV          = process.env.NODE_ENV !== "production";
const localhostPattern = /^https?:\/\/localhost(:\d+)?$/;

app.use(cors({
  origin: (origin, cb) => {
    if (!origin) return cb(null, true);
    if (IS_DEV && localhostPattern.test(origin)) return cb(null, true);
    if (allowedOrigins.includes(origin)) return cb(null, true);
    cb(new Error(`CORS: origin '${origin}' not allowed`));
  },
  credentials: true,
  methods:      ["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
  allowedHeaders: ["Content-Type", "Authorization"],
}));

// ─── Body Parsers ─────────────────────────────────────────────────────────────
app.use(express.json({ limit: "50mb" }));
app.use(express.urlencoded({ extended: true, limit: "50mb" }));

// ─── Static Uploads (thumbnail serving) ─────────────────────────────────────
app.use("/uploads", express.static(path.join(__dirname, "uploads")));

// ─── Health Check ─────────────────────────────────────────────────────────────
app.get("/health", (_req, res) => {
  res.json({
    status:           "online",
    service:          "Neuro-Fuzzy Aero-Inspector Node.js Gateway",
    timestamp:        new Date().toISOString(),
    pythonBridgeMode: process.env.PYTHON_BRIDGE_MODE || "http",
    db:               mongoose.connection.readyState === 1 ? "connected" : "disconnected",
  });
});

// ─── API Routes ───────────────────────────────────────────────────────────────
app.use("/api/sessions", sessionRoutes);
app.use("/api/inspect",  inspectRoutes);
app.use("/api/triage",   triageRoutes);
app.use("/api/metrics",  metricsRoutes);

// ─── 404 Handler ─────────────────────────────────────────────────────────────
app.use((_req, res) => res.status(404).json({ error: "Route not found" }));

// ─── Global Error Handler ────────────────────────────────────────────────────
// eslint-disable-next-line no-unused-vars
app.use((err, _req, res, _next) => {
  console.error("❌ Unhandled error:", err);
  const statusCode = err.statusCode || err.status || 500;
  res.status(statusCode).json({
    error: err.message || "Internal Server Error",
    ...(IS_DEV && { stack: err.stack }),
  });
});

// ─── MongoDB Connection → Start Server ───────────────────────────────────────
const MONGO_URI = process.env.MONGODB_URI;
if (!MONGO_URI) {
  console.error("❌  MONGODB_URI is not set in backend/.env — aborting.");
  process.exit(1);
}

mongoose
  .connect(MONGO_URI, { dbName: "aero_inspector" })
  .then(() => {
    console.log("✅  MongoDB Atlas connected (db: aero_inspector)");
    app.listen(PORT, () => {
      console.log(`\n🚀 Neuro-Fuzzy Aero-Inspector API running on http://localhost:${PORT}`);
      console.log(`   Python Bridge Mode : ${process.env.PYTHON_BRIDGE_MODE || "http"}`);
      console.log(`   Python API URL     : ${process.env.PYTHON_API_URL || "http://localhost:8000"}`);
      console.log(`   MongoDB            : ${MONGO_URI.replace(/:([^@]+)@/, ":****@")}`);
      console.log(`   Environment        : ${process.env.NODE_ENV || "development"}\n`);
    });
  })
  .catch((err) => {
    console.error("❌  MongoDB connection failed:", err.message);
    process.exit(1);
  });

export default app;
