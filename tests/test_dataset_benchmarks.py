"""
tests/test_dataset_benchmarks.py
Domain safety, benchmark validation, and Rule R4/R5 tests on real NEU metal defect data.
"""

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

TEST_DIR = PROJECT_ROOT / "data" / "splits" / "test"
MODEL_PATH = PROJECT_ROOT / "ml" / "models" / "checkpoints" / "mobilenetv3_aero.onnx"
LABELS_PATH = TEST_DIR / "labels.json"


@pytest.fixture(scope="module")
def real_test_data():
    """Load test images, ground truth labels, and metadata from real NEU test set."""
    assert TEST_DIR.exists(), f"Test directory {TEST_DIR} does not exist"
    assert LABELS_PATH.exists(), f"Labels file {LABELS_PATH} does not exist"

    with open(LABELS_PATH, "r") as f:
        data = json.load(f)

    metadata = data.get("_metadata", {})
    images = []
    labels = []
    subtypes = []

    for rel_path, meta in metadata.items():
        full_path = TEST_DIR / rel_path
        if full_path.exists():
            images.append(str(full_path))
            labels.append(int(meta["label"]))
            subtypes.append(meta.get("subtype", "unknown"))

    assert len(images) > 0, "No test images found"
    return {
        "images": images,
        "labels": labels,
        "subtypes": subtypes,
        "metadata": metadata,
    }


@pytest.fixture(scope="module")
def onnx_session():
    """Load ONNX runtime session for MobileNetV3."""
    assert MODEL_PATH.exists(), f"ONNX model {MODEL_PATH} does not exist"
    import onnxruntime as ort
    return ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])


class TestRealDatasetBenchmarks:
    """Benchmark tests validating the neuro-fuzzy pipeline on real NEU metal defect data."""

    def test_real_test_set_structure(self, real_test_data):
        """Verify the test set has balanced real benign and defect images."""
        labels = real_test_data["labels"]
        benign_count = sum(1 for y in labels if y == 0)
        defect_count = sum(1 for y in labels if y == 1)

        assert benign_count >= 20, f"Expected >= 20 benign images, got {benign_count}"
        assert defect_count >= 20, f"Expected >= 20 defect images, got {defect_count}"
        assert len(real_test_data["images"]) >= 40

    def test_real_images_readability(self, real_test_data):
        """All images in labels.json must be valid readable image files."""
        for path in real_test_data["images"][:20]:  # sample check
            img = cv2.imread(path)
            assert img is not None, f"Failed to read image at {path}"
            assert img.ndim == 3
            assert img.shape[0] > 0 and img.shape[1] > 0

    def test_onnx_model_inference_validity(self, real_test_data, onnx_session):
        """ONNX model must produce valid probabilities in [0, 1]."""
        from pipeline.inference import run_cnn
        for path in real_test_data["images"][:10]:
            img = cv2.imread(path)
            conf = run_cnn(img, str(MODEL_PATH))
            assert 0.0 <= conf <= 1.0, f"Confidence {conf} out of bounds"

    def test_hybrid_reduces_or_maintains_fnr(self, real_test_data):
        """
        Safety Critical Requirement:
        Hybrid neuro-fuzzy pipeline must have a False Negative Rate (missed defects)
        less than or equal to the binary baseline.
        """
        from pipeline.metrics import (
            compute_binary_metrics,
            hybrid_to_binary,
            run_baseline,
            run_cnn_batch,
            run_hybrid,
        )

        images = real_test_data["images"]
        y_true = real_test_data["labels"]

        confs, textures = run_cnn_batch(images, str(MODEL_PATH))
        base_preds = run_baseline(confs)
        triage_labels, _ = run_hybrid(confs, textures)
        hyb_preds = hybrid_to_binary(triage_labels)

        base_metrics = compute_binary_metrics(y_true, base_preds, "Baseline")
        hyb_metrics = compute_binary_metrics(y_true, hyb_preds, "Hybrid")

        base_fnr = base_metrics["false_negative_rate"]
        hyb_fnr = hyb_metrics["false_negative_rate"]

        assert hyb_fnr <= base_fnr, (
            f"Safety violation: Hybrid FNR ({hyb_fnr:.4f}) is higher than Baseline FNR ({base_fnr:.4f})"
        )

    def test_auto_clear_safety_rate(self, real_test_data):
        """
        Auto-Clear Safety:
        At least 80% of images automatically cleared (GREEN) must be truly benign.
        """
        from pipeline.metrics import run_cnn_batch, run_hybrid

        images = real_test_data["images"]
        y_true = real_test_data["labels"]

        confs, textures = run_cnn_batch(images, str(MODEL_PATH))
        triage_labels, _ = run_hybrid(confs, textures)

        green_total = sum(1 for lbl in triage_labels if lbl == "GREEN")
        green_benign = sum(
            1 for lbl, y in zip(triage_labels, y_true) if lbl == "GREEN" and y == 0
        )

        assert green_total > 0, "No images were auto-cleared"
        safety_rate = green_benign / green_total
        assert safety_rate >= 0.80, (
            f"Auto-clear safety rate ({safety_rate:.2%}) is below 80% safety threshold"
        )

    def test_rule_r4_scratches_routed_to_human_review(self, real_test_data):
        """
        Domain Safety - Rule R4:
        Real scratches (smooth surface blemishes) must be routed to YELLOW (human review)
        rather than triggering false RED alarms.
        """
        from pipeline.inference import process_image

        scratch_images = [
            img for img, st in zip(real_test_data["images"], real_test_data["subtypes"])
            if st == "scratch"
        ]
        assert len(scratch_images) >= 5, f"Not enough scratch images: {len(scratch_images)}"

        yellow_count = 0
        for path in scratch_images:
            res = process_image(path, str(MODEL_PATH), save_overlay=False)
            assert res["triage_label"] != "RED", (
                f"Rule R4 violation: Scratch {path} was escalated to RED instead of YELLOW"
            )
            if res["triage_label"] == "YELLOW":
                yellow_count += 1

        pct_yellow = yellow_count / len(scratch_images)
        assert pct_yellow >= 0.70, (
            f"Expected >= 70% of scratches routed to YELLOW, got {pct_yellow:.1%}"
        )

    def test_rule_r5_cracks_escalation(self, real_test_data):
        """
        Domain Safety - Rule R5:
        Real cracks (sharp high-texture edges) must be caught as defects (YELLOW or RED),
        and never auto-cleared as GREEN.
        """
        from pipeline.inference import process_image

        crack_images = [
            img for img, st in zip(real_test_data["images"], real_test_data["subtypes"])
            if st == "crack"
        ]
        assert len(crack_images) >= 5, f"Not enough crack images: {len(crack_images)}"

        escalated_or_reviewed = 0
        for path in crack_images:
            res = process_image(path, str(MODEL_PATH), save_overlay=False)
            assert res["triage_label"] != "GREEN", (
                f"Critical Safety Violation: Crack {path} was auto-cleared as GREEN!"
            )
            if res["triage_label"] in ("RED", "YELLOW"):
                escalated_or_reviewed += 1

        assert escalated_or_reviewed == len(crack_images), "All cracks must be caught"

    def test_edge_latency_benchmark(self, real_test_data):
        """
        Edge Performance:
        Full pipeline latency per image on CPU must average < 50ms (offline edge requirement).
        """
        from pipeline.metrics import measure_latency
        timing = measure_latency(real_test_data["images"][:15], str(MODEL_PATH))

        assert timing["full_pipeline_avg_ms"] < 50.0, (
            f"Latency too high: {timing['full_pipeline_avg_ms']} ms"
        )
        assert timing["model_size_mb"] < 25.0, (
            f"Model size too large: {timing['model_size_mb']} MB"
        )
