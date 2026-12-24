/**
 * backend/models/Session.js
 * Mongoose schema for an inspection session.
 * A session groups all images uploaded during a single user workflow.
 */
import mongoose from "mongoose";

const SessionSchema = new mongoose.Schema(
  {
    sessionId: {
      type: String,
      required: true,
      unique: true,
      index: true,
    },
    // Human-readable label, auto-generated on creation
    label: { type: String, required: true },
  },
  {
    timestamps: { createdAt: "createdAt", updatedAt: "updatedAt" },
  }
);

export const Session = mongoose.model("Session", SessionSchema);
