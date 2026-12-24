"""
pipeline/inference.py
Offline-first inference pipeline: CNN → FIS → triage.
Runs 100% locally with no AWS dependency.

Usage:
  python pipeline/inference.py --image path/to/image.jpg [--model path/to/model.onnx]
  python pipeline/inference.py --folder path/to/folder/  [--output results/]
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

IMG_SIZE = (224, 224)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

DEFAULT_MODEL_PATH = str(PROJECT_ROOT / "models" / "checkpoints" / "mobilenetv3_aircraft.onnx")
DEFAULT_TEXTURE_SCALE = 150.0
GREEN_THRESHOLD = 30.0
RED_THRESHOLD = 70.0

def get_texture_scale_for_model(model_path: str) -> float:
    """Returns calibrated texture variance normalisation scale based on model profile."""
    p = str(model_path).lower()
    if "aero" in p or "neu" in p or "steel" in p:
        return 800.0
    return 150.0



# --------------------------------------------------------------------------- #
# Preprocessing                                                               #
# --------------------------------------------------------------------------- #

def preprocess(img_bgr: np.ndarray) -> np.ndarray:
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, IMG_SIZE)
    img_float = img_resized.astype(np.float32) / 255.0
    img_norm = (img_float - IMAGENET_MEAN) / IMAGENET_STD
    img_chw = img_norm.transpose(2, 0, 1)
    return np.expand_dims(img_chw, axis=0)


def compute_texture_variance(img_bgr: np.ndarray, texture_scale: float = DEFAULT_TEXTURE_SCALE) -> float:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return min(float(lap.var()) / float(texture_scale), 1.0)


# --------------------------------------------------------------------------- #
# CNN                                                                         #
# --------------------------------------------------------------------------- #

_onnx_session = None


def load_model(model_path: str):
    global _onnx_session
    if _onnx_session is None:
        import onnxruntime as ort
        _onnx_session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        log.info(f"Loaded ONNX model: {model_path}")
    return _onnx_session


def run_cnn(img_bgr: np.ndarray, model_path: str) -> float:
    session = load_model(model_path)
    input_name = session.get_inputs()[0].name
    logits = session.run(None, {input_name: preprocess(img_bgr)})[0][0]
    exp_logits = np.exp(logits - logits.max())
    probs = exp_logits / exp_logits.sum()
    return float(probs[1])  # defect class = index 1


# --------------------------------------------------------------------------- #
# Triage                                                                      #
# --------------------------------------------------------------------------- #

_fis = None


def get_fis():
    global _fis
    if _fis is None:
        from fuzzy.fis_config import build_fis
        _fis = build_fis()
    return _fis


def run_triage(cnn_confidence: float, texture_variance: float) -> tuple[float, str]:
    fis = get_fis()
    fis.input["confidence"] = cnn_confidence
    fis.input["texture"] = texture_variance
    fis.compute()
    score = float(fis.output["severity"])
    if score < GREEN_THRESHOLD:
        label = "GREEN"
    elif score < RED_THRESHOLD:
        label = "YELLOW"
    else:
        label = "RED"
    return score, label


# --------------------------------------------------------------------------- #
# Grad-CAM overlay                                                            #
# --------------------------------------------------------------------------- #

def generate_overlay(img_bgr: np.ndarray, triage_label: str) -> np.ndarray:
    from pipeline.gradcam import apply_gradcam_overlay
    return apply_gradcam_overlay(img_bgr, triage_label)


# --------------------------------------------------------------------------- #
# Single image pipeline                                                       #
# --------------------------------------------------------------------------- #

def process_image(
    image_path: str,
    model_path: str = DEFAULT_MODEL_PATH,
    save_overlay: bool = True,
    texture_scale: float = None,
) -> dict:
    t0 = time.time()
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise ValueError(f"Cannot read image: {image_path}")

    if texture_scale is None:
        texture_scale = get_texture_scale_for_model(model_path)

    cnn_confidence = run_cnn(img_bgr, model_path)
    texture_variance = compute_texture_variance(img_bgr, texture_scale)
    severity_score, label = run_triage(cnn_confidence, texture_variance)
    elapsed_ms = round((time.time() - t0) * 1000, 1)

    result = {
        "image_path": image_path,
        "triage_label": label,
        "severity_score": round(severity_score, 2),
        "cnn_confidence": round(cnn_confidence, 4),
        "texture_variance": round(texture_variance, 4),
        "inference_ms": elapsed_ms,
    }

    if save_overlay:
        overlay = generate_overlay(img_bgr, label)
        overlay_path = Path(image_path).with_name(f"{Path(image_path).stem}_triage.jpg")
        cv2.imwrite(str(overlay_path), overlay)
        result["overlay_path"] = str(overlay_path)

    log.info(
        f"[{label}] severity={severity_score:.1f} "
        f"cnn={cnn_confidence:.3f} tex={texture_variance:.3f} ({elapsed_ms}ms)"
    )
    return result


# --------------------------------------------------------------------------- #
# Batch folder mode                                                           #
# --------------------------------------------------------------------------- #

def process_folder(
    folder_path: str,
    model_path: str = DEFAULT_MODEL_PATH,
    output_dir: str = "results",
    texture_scale: float = None,
) -> list[dict]:
    if texture_scale is None:
        texture_scale = get_texture_scale_for_model(model_path)
    folder = Path(folder_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
    images = [p for p in folder.rglob("*") if p.suffix.lower() in image_extensions]

    log.info(f"Processing {len(images)} images from {folder_path}")
    results = []

    for img_path in images:
        try:
            result = process_image(str(img_path), model_path, texture_scale=texture_scale)
            results.append(result)
        except Exception as e:
            log.error(f"Failed to process {img_path}: {e}")

    # Summary
    counts = {"GREEN": 0, "YELLOW": 0, "RED": 0}
    for r in results:
        counts[r["triage_label"]] = counts.get(r["triage_label"], 0) + 1

    total = len(results)
    summary = {
        "total_images": total,
        "green_count": counts["GREEN"],
        "yellow_count": counts["YELLOW"],
        "red_count": counts["RED"],
        "auto_clear_pct": round(counts["GREEN"] / total * 100, 1) if total else 0,
        "human_review_pct": round((counts["YELLOW"] + counts["RED"]) / total * 100, 1) if total else 0,
        "results": results,
    }

    summary_path = output / "triage_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    log.info(f"\n=== Triage Summary ===")
    log.info(f"  🟢 GREEN  (auto-clear):  {counts['GREEN']:4d}  ({summary['auto_clear_pct']}%)")
    log.info(f"  🟡 YELLOW (human review):{counts['YELLOW']:4d}")
    log.info(f"  🔴 RED    (escalate):    {counts['RED']:4d}")
    log.info(f"  Results saved: {summary_path}")

    return results


# --------------------------------------------------------------------------- #
# CLI                                                                         #
# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser(description="Neuro-Fuzzy Aero-Inspector — Offline Inference")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", help="Path to a single image")
    group.add_argument("--folder", help="Path to a folder of images (batch mode)")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="Path to ONNX model file")
    parser.add_argument("--output", default="results", help="Output directory for batch results")
    parser.add_argument("--no-overlay", action="store_true", help="Skip Grad-CAM overlay generation")
    args = parser.parse_args()

    if args.image:
        result = process_image(args.image, args.model, save_overlay=not args.no_overlay)
        print(json.dumps(result, indent=2))
    else:
        process_folder(args.folder, args.model, output_dir=args.output)


if __name__ == "__main__":
    main()

