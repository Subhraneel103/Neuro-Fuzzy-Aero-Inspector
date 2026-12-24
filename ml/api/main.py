"""
api/main.py
FastAPI + Uvicorn REST API backend for Neuro-Fuzzy Aero-Inspector.

Endpoints:
  GET  /health           - System health and model availability check
  GET  /rules            - Membership functions, rules, and triage threshold configs
  POST /inspect          - Upload image -> MobileNetV3 CNN -> Laplacian Texture -> FIS triage
  POST /fis/evaluate     - Direct test of FIS controller with numeric confidence & texture values
  GET  /metrics/summary  - Returns baseline vs. hybrid metrics report if generated

Run locally via Uvicorn:
  uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import base64
import json
import logging
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Ensure ml/ root is in sys.path (and keep project root for .env/results)
ML_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = ML_ROOT.parent
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

# Load .env from project root so ONNX_MODEL_PATH (and others) can be set there
try:
    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    load_dotenv(PROJECT_ROOT / "backend" / ".env", override=False)
except ImportError:
    pass  # python-dotenv not installed — rely on shell env vars

from fuzzy.fis_config import build_fis, get_membership_values, triage_label
from pipeline.gradcam import apply_gradcam_overlay
from pipeline.inference import (
    GREEN_THRESHOLD,
    RED_THRESHOLD,
    compute_texture_variance,
    get_texture_scale_for_model,
    load_model,
    preprocess,
)

log = logging.getLogger("uvicorn.error")

# --------------------------------------------------------------------------- #
# FastAPI App Initialization & CORS                                           #
# --------------------------------------------------------------------------- #

app = FastAPI(
    title="✈️ Neuro-Fuzzy Aero-Inspector API",
    description=(
        "Edge-ready REST API powered by FastAPI and Uvicorn. "
        "Fuses MobileNetV3 feature extraction with Mamdani Fuzzy Inference "
        "for aircraft surface defect triage (Green / Yellow / Red)."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Model path: prefer ONNX_MODEL_PATH env var, fall back to ml/models/checkpoints/mobilenetv3_aircraft.onnx
_default_onnx = str(ML_ROOT / "models" / "checkpoints" / "mobilenetv3_aircraft.onnx")
_env_onnx = os.environ.get("ONNX_MODEL_PATH")
if _env_onnx:
    _env_path = Path(_env_onnx)
    DEFAULT_MODEL_PATH = str(_env_path if _env_path.is_absolute() or _env_path.exists() else (ML_ROOT / _env_path))
else:
    DEFAULT_MODEL_PATH = _default_onnx
log.info(f"[model] Using ONNX model: {DEFAULT_MODEL_PATH}")

# Cache FIS system simulation
_fis_instance = None


def get_cached_fis():
    global _fis_instance
    if _fis_instance is None:
        _fis_instance = build_fis()
    return _fis_instance


# --------------------------------------------------------------------------- #
# Pydantic Schemas                                                           #
# --------------------------------------------------------------------------- #

class FISEvaluationRequest(BaseModel):
    confidence: float = Field(..., ge=0.0, le=1.0, description="CNN softmax confidence for defect class")
    texture: float = Field(..., ge=0.0, le=1.0, description="Normalized Laplacian texture variance (0-1)")


class FISEvaluationResponse(BaseModel):
    confidence: float
    texture: float
    severity_score: float
    triage_label: str
    action: str
    membership: dict


class InspectionResponse(BaseModel):
    image_id: str
    aircraft_id: str
    timestamp: str
    triage_label: str
    severity_score: float
    cnn_confidence: float
    texture_variance: float
    action: str
    inference_ms: float
    overlay_base64: Optional[str] = None


# --------------------------------------------------------------------------- #
# Endpoints                                                                   #
# --------------------------------------------------------------------------- #

@app.get("/health", tags=["System"])
def health_check():
    """Health check endpoint confirming API status, model presence, and FIS readiness."""
    model_exists = Path(DEFAULT_MODEL_PATH).exists()
    return {
        "status": "online",
        "service": "Neuro-Fuzzy Aero-Inspector API",
        "model_path": DEFAULT_MODEL_PATH,
        "model_available": model_exists,
        "fis_initialized": True,
        "server_time": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
    }


@app.get("/rules", tags=["Fuzzy Logic"])
def get_rules_configuration():
    """Returns rulebase configuration, threshold bands, and membership metadata."""
    return {
        "thresholds": {
            "green_upper": GREEN_THRESHOLD,
            "red_lower": RED_THRESHOLD,
            "bands": {
                "GREEN": "Score < 30 (Auto-Cleared, ~90% load)",
                "YELLOW": "30 <= Score < 70 (Flagged for human mechanic review)",
                "RED": "Score >= 70 (Immediate safety escalation / grounding)",
            },
        },
        "rule_base": [
            {"id": "R1", "if": "confidence=Low AND texture=Low", "then": "severity=Benign (GREEN)"},
            {"id": "R2", "if": "confidence=Low AND texture=High", "then": "severity=Ambiguous (YELLOW)"},
            {"id": "R3", "if": "confidence=Medium", "then": "severity=Ambiguous (YELLOW)"},
            {"id": "R4", "if": "confidence=High AND texture=Low", "then": "severity=Ambiguous (YELLOW) [Anti-overconfidence paint-scratch trap]"},
            {"id": "R5", "if": "confidence=High AND texture=High", "then": "severity=Critical (RED)"},
        ],
    }


@app.post("/fis/evaluate", response_model=FISEvaluationResponse, tags=["Fuzzy Logic"])
def evaluate_fis(payload: FISEvaluationRequest):
    """
    Directly evaluate the Mamdani Fuzzy Inference System for arbitrary confidence
    and texture values. Useful for sanity checking rules like R4.
    """
    fis = get_cached_fis()
    fis.input["confidence"] = payload.confidence
    fis.input["texture"] = payload.texture
    fis.compute()
    severity = float(fis.output["severity"])
    label = triage_label(severity, GREEN_THRESHOLD, RED_THRESHOLD)

    actions = {
        "GREEN": "Auto-cleared. No manual inspection required.",
        "YELLOW": "Flagged for human mechanic review (material ambiguity).",
        "RED": "CRITICAL ESCALATION — Ground aircraft for non-destructive testing.",
    }

    membership_info = get_membership_values(payload.confidence, payload.texture)

    return FISEvaluationResponse(
        confidence=payload.confidence,
        texture=payload.texture,
        severity_score=round(severity, 2),
        triage_label=label,
        action=actions.get(label, ""),
        membership={
            "confidence": membership_info["confidence"],
            "texture": membership_info["texture"],
        },
    )


@app.post("/inspect", response_model=InspectionResponse, tags=["Inference"])
async def inspect_surface_image(
    file: UploadFile = File(..., description="High-resolution aircraft surface image patch"),
    aircraft_id: str = Form("TAIL-001", description="Aircraft registration or tail ID"),
    include_overlay: bool = Form(True, description="Whether to include Base64-encoded Grad-CAM overlay"),
):
    """
    Ingests an aircraft surface image, runs MobileNetV3 CNN inference,
    computes Laplacian texture variance, defuzzifies the severity via FIS,
    and returns a full triage verdict.
    """
    t0 = time.time()

    # Read image bytes
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img_bgr is None:
        raise HTTPException(status_code=400, detail="Invalid image payload. Unable to decode image.")

    # Check if ONNX model is available
    if not Path(DEFAULT_MODEL_PATH).exists():
        raise HTTPException(
            status_code=503,
            detail=(
                f"Model file not found at '{DEFAULT_MODEL_PATH}'. "
                "Please run `python models/export_dummy_onnx.py` or train the model first."
            ),
        )

    # 1. CNN Inference
    session = load_model(DEFAULT_MODEL_PATH)
    input_name = session.get_inputs()[0].name
    preprocessed_tensor = preprocess(img_bgr)
    logits = session.run(None, {input_name: preprocessed_tensor})[0][0]
    exp_logits = np.exp(logits - logits.max())
    probs = exp_logits / exp_logits.sum()
    cnn_confidence = float(probs[1]) if len(probs) > 1 else float(probs[0])

    # 2. Laplacian Texture Variance (calibrated for aircraft aluminium: scale=150.0)
    texture_scale = float(
        os.environ.get("TEXTURE_SCALE", get_texture_scale_for_model(DEFAULT_MODEL_PATH))
    )
    texture_variance = compute_texture_variance(img_bgr, texture_scale=texture_scale)

    # 3. Fuzzy Inference Triage
    fis = get_cached_fis()
    fis.input["confidence"] = cnn_confidence
    fis.input["texture"] = texture_variance
    fis.compute()
    severity_score = float(fis.output["severity"])
    label = triage_label(severity_score, GREEN_THRESHOLD, RED_THRESHOLD)

    # 4. Optional Grad-CAM overlay
    overlay_b64 = None
    if include_overlay:
        overlay = apply_gradcam_overlay(img_bgr, label)
        success, encoded_img = cv2.imencode(".jpg", overlay)
        if success:
            overlay_b64 = base64.b64encode(encoded_img.tobytes()).decode("utf-8")

    elapsed_ms = round((time.time() - t0) * 1000, 2)
    actions = {
        "GREEN": "Auto-cleared. No manual inspection required.",
        "YELLOW": "Flagged for human mechanic review (material ambiguity).",
        "RED": "CRITICAL ESCALATION — Ground aircraft for non-destructive testing.",
    }

    return InspectionResponse(
        image_id=str(uuid.uuid4()),
        aircraft_id=aircraft_id,
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        triage_label=label,
        severity_score=round(severity_score, 2),
        cnn_confidence=round(cnn_confidence, 4),
        texture_variance=round(texture_variance, 4),
        action=actions.get(label, ""),
        inference_ms=elapsed_ms,
        overlay_base64=overlay_b64,
    )


@app.get("/metrics/summary", tags=["Validation"])
def get_metrics_summary():
    """Returns the latest baseline vs. hybrid metrics comparison if generated."""
    report_file = PROJECT_ROOT / "results" / "aircraft" / "metrics_report.json"
    if not report_file.exists():
        report_file = PROJECT_ROOT / "results" / "neu" / "metrics_report.json"
    if not report_file.exists():
        return {
            "message": "Metrics report not yet generated. Run `python ml/pipeline/metrics.py` on your test dataset.",
            "report_path": str(report_file),
            "generated": False,
        }

    with open(report_file, "r") as f:
        data = json.load(f)

    return {
        "generated": True,
        "baseline": data.get("baseline"),
        "hybrid": data.get("hybrid"),
        "triage": data.get("triage"),
        "edge": data.get("edge"),
    }

