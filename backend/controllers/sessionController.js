/**
 * backend/controllers/sessionController.js
 * POST /api/sessions  → createNewSession
 * GET  /api/sessions  → listSessions
 */
import { v4 as uuidv4 } from "uuid";
import { createSession, listSessions } from "../services/mongoService.js";

/**
 * POST /api/sessions
 * Creates a new session and returns its ID + label.
 * The frontend calls this when the mechanic clicks "Create New Session".
 */
export async function createNewSession(req, res) {
  const sessionId = uuidv4();
  const session = await createSession(sessionId);

  return res.status(201).json({
    session_id: session.sessionId,
    label:      session.label,
    created_at: session.createdAt,
  });
}

/**
 * GET /api/sessions
 * Returns all sessions sorted newest-first (for the metrics history table).
 */
export async function getAllSessions(req, res) {
  const sessions = await listSessions();
  return res.status(200).json(sessions.map(s => ({
    session_id: s.sessionId,
    label:      s.label,
    created_at: s.createdAt,
  })));
}
