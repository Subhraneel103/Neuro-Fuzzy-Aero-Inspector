/**
 * backend/routes/sessionRoutes.js
 * POST /api/sessions  → createNewSession
 * GET  /api/sessions  → getAllSessions
 */
import { Router } from "express";
import { createNewSession, getAllSessions } from "../controllers/sessionController.js";

const router = Router();

/** Create a new inspection session (called when mechanic clicks "New Session") */
router.post("/", createNewSession);

/** List all past sessions (for metrics history table) */
router.get("/", getAllSessions);

export default router;
