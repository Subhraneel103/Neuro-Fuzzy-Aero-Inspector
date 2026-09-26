/**
 * server.js
 * Neuro-Fuzzy Aero-Inspector — Express 5 Entry Point
 *
 * Starts the Node.js/Express API gateway that:
 *  - Bridges uploaded images to the Python ML pipeline
 *  - Persists results to AWS DynamoDB
 *  - Exposes REST endpoints for the React/Next.js frontend
 */

import "dotenv/config";
import express from "express";
import cors from "cors";
import helmet from "helmet";
import morgan from "morgan";
import path from "path";
import { fileURLToPath } from "url";

// ─── Route Imports ──────────────────────────────────────────────────────────
import inspectRoutes from "./routes/inspectRoutes.js";
import triageRoutes from "./routes/triageRoutes.js";
import metricsRoutes from "./routes/metricsRoutes.js";

// ─── ESM __dirname shim ───────────────────────────────────────────────────────
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// ─── App Initialisation ───────────────────────────────────────────────────────
const app = express();
const PORT = process.env.PORT || 3001;

// ─── Security & Logging Middleware ────────────────────────────────────────────
app.use(helmet());
app.use(morgan(process.env.NODE_ENV === "production" ? "combined" : "dev"));

// ─── CORS ─────────────────────────────────────────────────────────────────────
const allowedOrigins = (process.env.CORS_ORIGINS || "http://localhost:3000")
  .split(",")
  .map((o) => o.trim());

app.use(
  cors({
    origin: (origin, cb) => {
      // Allow requests with no origin (Postman, curl, server-to-server)
      if (!origin || allowedOrigins.includes(origin)) return cb(null, true);
      cb(new Error(`CORS: origin '${origin}' not allowed`));
    },
    credentials: true,
    methods: ["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allowedHeaders: ["Content-Type", "Authorization"],
  })
);

// ─── Body Parsers ─────────────────────────────────────────────────────────────
app.use(express.json({ limit: "50mb" }));
app.use(express.urlencoded({ extended: true, limit: "50mb" }));

// ─── Static Uploads (optional direct access) ─────────────────────────────────
app.use("/uploads", express.static(path.join(__dirname, "uploads")));

// ─── Health Check ─────────────────────────────────────────────────────────────
app.get("/health", (_req, res) => {
  res.json({
    status: "online",
    service: "Neuro-Fuzzy Aero-Inspector Node.js Gateway",
    timestamp: new Date().toISOString(),
    pythonBridgeMode: process.env.PYTHON_BRIDGE_MODE || "http",
  });
});

// ─── API Routes ───────────────────────────────────────────────────────────────
app.use("/api/inspect", inspectRoutes);
app.use("/api/triage", triageRoutes);
app.use("/api/metrics", metricsRoutes);

// ─── 404 Handler ─────────────────────────────────────────────────────────────
app.use((_req, res) => {
  res.status(404).json({ error: "Route not found" });
});

// ─── Global Error Handler (Express 5 catches async throws natively) ───────────
// eslint-disable-next-line no-unused-vars
app.use((err, _req, res, _next) => {
  console.error("❌ Unhandled error:", err);
  const statusCode = err.statusCode || err.status || 500;
  res.status(statusCode).json({
    error: err.message || "Internal Server Error",
    ...(process.env.NODE_ENV === "development" && { stack: err.stack }),
  });
});

// ─── Start Server ─────────────────────────────────────────────────────────────
app.listen(PORT, () => {
  console.log(`\n🚀 Neuro-Fuzzy Aero-Inspector API running on http://localhost:${PORT}`);
  console.log(`   Python Bridge Mode : ${process.env.PYTHON_BRIDGE_MODE || "http"}`);
  console.log(`   Python API URL     : ${process.env.PYTHON_API_URL || "http://localhost:8000"}`);
  console.log(`   DynamoDB Table     : ${process.env.DYNAMODB_TABLE || "Inspections"}`);
  console.log(`   Environment        : ${process.env.NODE_ENV || "development"}\n`);
});

export default app;
