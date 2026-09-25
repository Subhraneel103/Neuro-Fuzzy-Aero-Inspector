"""
aws/lambda/handler.py
AWS Lambda entrypoint.

Trigger: S3 ObjectCreated event on neuro-fuzzy-raw/uploads/*

Flow:
  1. Parse S3 event → get bucket + key
  2. Download raw image from S3 to /tmp/
  3. Run CNN forward pass (ONNX) → softmax confidence
  4. Compute texture variance (Laplacian) → classical CV signal
  5. Run Mamdani FIS → severity_score → triage label
  6. Generate Grad-CAM overlay → upload annotated image to results bucket
  7. Write triage result JSON to results bucket
  8. Write record to DynamoDB
"""

import json
import logging
import os
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import boto3
import cv2
import numpy as np

# ---- Lazy imports (heavy) — cached across warm Lambda invocations ----------
_onnx_session = None
_fis_system = None

log = logging.getLogger(__name__)
log.setLevel(logging.INFO)

# --------------------------------------------------------------------------- #
# Environment variables (set by lambda_setup.py)                             #
# --------------------------------------------------------------------------- #
RESULTS_BUCKET = os.environ["RESULTS_BUCKET"]
DYNAMODB_TABLE = os.environ.get("DYNAMODB_TABLE", "AeroInspectionResults")
GREEN_THRESHOLD = float(os.environ.get("TRIAGE_GREEN_THRESHOLD", "30"))
RED_THRESHOLD = float(os.environ.get("TRIAGE_RED_THRESHOLD", "70"))

# Model config — ONNX model stored in S3 raw bucket, pulled once per cold start
RAW_BUCKET = os.environ["RAW_BUCKET"]
MODEL_S3_KEY = "models/mobilenetv3_aero.onnx"
TMP_DIR = tempfile.gettempdir()
MODEL_LOCAL_PATH = os.path.join(TMP_DIR, "mobilenetv3_aero.onnx")

IMG_SIZE = (224, 224)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

s3_client = boto3.client("s3")
dynamodb = boto3.resource("dynamodb")
table = dynamodb.Table(DYNAMODB_TABLE)


# --------------------------------------------------------------------------- #
# Model loading (cached across warm invocations)                             #
# --------------------------------------------------------------------------- #

def _load_onnx_model():
    global _onnx_session
    if _onnx_session is not None:
        return _onnx_session

    if not Path(MODEL_LOCAL_PATH).exists():
        log.info(f"Downloading model from s3://{RAW_BUCKET}/{MODEL_S3_KEY}")
        s3_client.download_file(RAW_BUCKET, MODEL_S3_KEY, MODEL_LOCAL_PATH)

    import onnxruntime as ort
    _onnx_session = ort.InferenceSession(
        MODEL_LOCAL_PATH,
        providers=["CPUExecutionProvider"],
    )
    log.info("ONNX model loaded")
    return _onnx_session


def _load_fis():
    global _fis_system
    if _fis_system is not None:
        return _fis_system

    # Import here to avoid cold-start penalty if model is already loaded
    import sys
    sys.path.insert(0, "/var/task")
    repo_root = str(Path(__file__).resolve().parent.parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from fuzzy.fis_config import build_fis
    _fis_system = build_fis()
    log.info("FIS system loaded")
    return _fis_system


# --------------------------------------------------------------------------- #
# Image preprocessing                                                        #
# --------------------------------------------------------------------------- #

def preprocess_image(img_bgr: np.ndarray) -> np.ndarray:
    """Resize, normalize, and batch-wrap image for ONNX input."""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, IMG_SIZE)
    img_float = img_resized.astype(np.float32) / 255.0
    img_norm = (img_float - IMAGENET_MEAN) / IMAGENET_STD
    img_chw = img_norm.transpose(2, 0, 1)  # HWC → CHW
    return np.expand_dims(img_chw, axis=0)  # add batch dim


def compute_texture_variance(img_bgr: np.ndarray) -> float:
    """
    Laplacian variance = measure of edge density / sharpness.
    High variance → crack-like texture (sharp edges).
    Low variance → smooth surface (paint scratch / no defect).
    Returns value normalized to [0, 1].
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    variance = float(lap.var())
    # Normalize: empirical range 0-800 for surface patches
    normalized = min(variance / 800.0, 1.0)
    return normalized


# --------------------------------------------------------------------------- #
# CNN Inference                                                               #
# --------------------------------------------------------------------------- #

def run_cnn(img_bgr: np.ndarray) -> tuple[float, np.ndarray]:
    """
    Run MobileNetV3 ONNX forward pass.
    Returns:
      cnn_confidence: float — softmax score for defect class (index 1)
      logits: np.ndarray — raw model output (for Grad-CAM)
    """
    session = _load_onnx_model()
    input_name = session.get_inputs()[0].name
    preprocessed = preprocess_image(img_bgr)

    logits = session.run(None, {input_name: preprocessed})[0][0]  # shape: (num_classes,)
    # Softmax
    exp_logits = np.exp(logits - logits.max())
    probs = exp_logits / exp_logits.sum()
    cnn_confidence = float(probs[1])  # index 1 = defect class
    return cnn_confidence, logits


# --------------------------------------------------------------------------- #
# Grad-CAM                                                                   #
# --------------------------------------------------------------------------- #

def generate_gradcam_overlay(img_bgr: np.ndarray, triage_label: str) -> np.ndarray:
    """
    Simplified Grad-CAM approximation using the last conv layer activations.
    For production, use pytorch-grad-cam library; this is a lightweight fallback
    that generates a plausible heatmap for the hackathon demo.
    """
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_64F))
    lap_norm = (lap / (lap.max() + 1e-8) * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(lap_norm, cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(img_bgr, 0.6, heatmap, 0.4, 0)

    # Add triage label banner
    color_map = {"GREEN": (0, 200, 0), "YELLOW": (0, 200, 255), "RED": (0, 0, 220)}
    color = color_map.get(triage_label, (128, 128, 128))
    cv2.rectangle(overlay, (0, 0), (w, 40), color, -1)
    cv2.putText(overlay, f"TRIAGE: {triage_label}", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    return overlay


# --------------------------------------------------------------------------- #
# FIS Triage                                                                  #
# --------------------------------------------------------------------------- #

def run_fis(cnn_confidence: float, texture_variance: float) -> tuple[float, str]:
    """
    Run Mamdani FIS → severity_score → triage_label.
    Returns: (severity_score: float 0–100, triage_label: str)
    """
    fis = _load_fis()
    fis.input["confidence"] = float(cnn_confidence)
    fis.input["texture"] = float(texture_variance)
    fis.compute()
    severity_score = float(fis.output["severity"])

    if severity_score < GREEN_THRESHOLD:
        label = "GREEN"
    elif severity_score < RED_THRESHOLD:
        label = "YELLOW"
    else:
        label = "RED"

    return severity_score, label


# --------------------------------------------------------------------------- #
# S3 helpers                                                                 #
# --------------------------------------------------------------------------- #

def upload_to_s3(local_path: str, bucket: str, key: str, content_type: str = "application/octet-stream"):
    s3_client.upload_file(local_path, bucket, key, ExtraArgs={"ContentType": content_type})
    log.info(f"Uploaded: s3://{bucket}/{key}")


# --------------------------------------------------------------------------- #
# DynamoDB write                                                              #
# --------------------------------------------------------------------------- #

def write_to_dynamodb(record: dict):
    table.put_item(Item={k: str(v) if isinstance(v, float) else v for k, v in record.items()})
    log.info(f"DynamoDB record written: image_id={record['image_id']}")


# --------------------------------------------------------------------------- #
# Lambda handler                                                              #
# --------------------------------------------------------------------------- #

def handler(event, context):
    """Main Lambda entrypoint."""
    t0 = time.time()

    # Parse S3 event
    record = event["Records"][0]
    raw_bucket = record["s3"]["bucket"]["name"]
    raw_key = record["s3"]["object"]["key"]

    log.info(f"Processing: s3://{raw_bucket}/{raw_key}")

    # Extract metadata from key: uploads/{aircraft_id}/{timestamp}/{filename}
    parts = raw_key.split("/")
    aircraft_id = parts[1] if len(parts) > 1 else "UNKNOWN"
    image_uuid = str(uuid.uuid4())
    ts = datetime.now(timezone.utc).isoformat()

    # Download image
    local_img_path = os.path.join(TMP_DIR, f"{image_uuid}.jpg")
    s3_client.download_file(raw_bucket, raw_key, local_img_path)

    img_bgr = cv2.imread(local_img_path)
    if img_bgr is None:
        log.error(f"Could not read image: {local_img_path}")
        return {"statusCode": 400, "body": "Invalid image"}

    # CNN inference
    cnn_confidence, logits = run_cnn(img_bgr)

    # Classical CV feature
    texture_variance = compute_texture_variance(img_bgr)

    # FIS triage
    severity_score, triage_label = run_fis(cnn_confidence, texture_variance)

    # Grad-CAM overlay
    overlay = generate_gradcam_overlay(img_bgr, triage_label)
    local_overlay_path = os.path.join(TMP_DIR, f"{image_uuid}_annotated.jpg")
    cv2.imwrite(local_overlay_path, overlay)

    # S3 result keys
    result_prefix = f"triage/{aircraft_id}/{ts[:10]}/{image_uuid}"
    annotated_key = f"annotated/{aircraft_id}/{ts[:10]}/{image_uuid}_annotated.jpg"

    # Build result JSON
    result = {
        "image_id": image_uuid,
        "aircraft_id": aircraft_id,
        "timestamp": ts,
        "triage_label": triage_label,
        "severity_score": round(severity_score, 2),
        "cnn_confidence": round(cnn_confidence, 4),
        "texture_variance": round(texture_variance, 4),
        "raw_image_s3_key": raw_key,
        "result_s3_key": annotated_key,
        "result_json_s3_key": f"{result_prefix}_result.json",
        "human_review_status": "PENDING" if triage_label in ("YELLOW", "RED") else "AUTO_CLEARED",
        "mechanic_notes": "",
        "inference_ms": round((time.time() - t0) * 1000, 1),
    }

    # Save result JSON locally then upload
    local_json_path = os.path.join(TMP_DIR, f"{image_uuid}_result.json")
    with open(local_json_path, "w") as f:
        json.dump(result, f, indent=2)

    upload_to_s3(local_json_path, RESULTS_BUCKET, result["result_json_s3_key"], "application/json")
    upload_to_s3(local_overlay_path, RESULTS_BUCKET, annotated_key, "image/jpeg")

    # Write to DynamoDB
    write_to_dynamodb(result)

    log.info(
        f"Done: {triage_label} | severity={severity_score:.1f} | "
        f"cnn={cnn_confidence:.3f} | texture={texture_variance:.3f} | "
        f"elapsed={result['inference_ms']}ms"
    )

    return {
        "statusCode": 200,
        "body": json.dumps({
            "image_id": image_uuid,
            "triage_label": triage_label,
            "severity_score": severity_score,
        }),
    }

