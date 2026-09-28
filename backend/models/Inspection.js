/**
 * backend/models/Inspection.js
 * Mongoose schema for a single image inspection record.
 * Replaces the in-memory mock store and AWS DynamoDB backends.
 */
import mongoose from "mongoose";

const InspectionSchema = new mongoose.Schema(
  {
    // ── Identifiers ────────────────────────────────────────────────────────────
    sessionId: {
      type: String,
      required: true,
      index: true,
    },
    batchId: {
      type: String,
      required: true,
      index: true,
    },
    inspectionId: {
      type: String,
      required: true,
    },

    // ── Image / Aircraft metadata ──────────────────────────────────────────────
    imagePath: { type: String, required: true },
    aircraftId: { type: String, default: "UNKNOWN" },

    // ── ML outputs ────────────────────────────────────────────────────────────
    triageBand: {
      type: String,
      enum: ["GREEN", "YELLOW", "RED"],
      required: true,
    },
    severityScore: { type: Number },
    cnnConfidence: { type: Number },
    textureVariance: { type: Number },
    inferenceMs: { type: Number },

    // ── Human-in-the-loop review ───────────────────────────────────────────────
    humanReviewStatus: {
      type: String,
      enum: ["Pending", "Benign", "Defect"],
      default: "Pending",
    },
    reviewedAt: { type: Date },
    reviewerNote: { type: String },
  },
  {
    timestamps: { createdAt: "createdAt", updatedAt: "updatedAt" },
  }
);

// Compound index for fast per-session + per-batch queries
InspectionSchema.index({ sessionId: 1, batchId: 1 });
// Unique constraint so same image in same batch isn't duplicated
InspectionSchema.index({ batchId: 1, inspectionId: 1 }, { unique: true });

export const Inspection = mongoose.model("Inspection", InspectionSchema);
