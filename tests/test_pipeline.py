"""
tests/test_pipeline.py
Local unit + integration tests for the Neuro-Fuzzy Aero-Inspector pipeline.
No AWS credentials or internet connection required.

Run all tests:
  pytest tests/test_pipeline.py -v

Run a specific group:
  pytest tests/test_pipeline.py -v -k "fis"
  pytest tests/test_pipeline.py -v -k "cnn"
  pytest tests/test_pipeline.py -v -k "metrics"

Run with coverage:
  pytest tests/test_pipeline.py --cov=fuzzy --cov=pipeline --cov-report=term-missing
"""

import json
import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

# Make sure project root is on PYTHONPATH
sys.path.insert(0, str(Path(__file__).parent.parent))

# ============================================================================ #
# Fixtures                                                                     #
# ============================================================================ #

@pytest.fixture(scope="session")
def sample_image_bgr():
    """224×224 synthetic BGR image (random pixel values)."""
    np.random.seed(42)
    return np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)


@pytest.fixture(scope="session")
def scratch_image_bgr():
    """Synthetic image with a horizontal scratch line — high texture variance."""
    img = np.ones((224, 224, 3), dtype=np.uint8) * 180  # gray base
    cv2.line(img, (20, 112), (204, 112), (0, 0, 0), 2)   # scratch
    return img


@pytest.fixture(scope="session")
def smooth_image_bgr():
    """Uniform gray image — very low texture variance (benign-like)."""
    return np.ones((224, 224, 3), dtype=np.uint8) * 160


@pytest.fixture(scope="session")
def onnx_model_path():
    """Return path to ONNX model. Skip test if not found."""
    path = Path(__file__).resolve().parent.parent / "ml" / "models" / "checkpoints" / "mobilenetv3_aero.onnx"
    if not path.exists():
        pytest.skip(
            "ONNX model not found. Run: python models/export_dummy_onnx.py"
        )
    return str(path)


@pytest.fixture(scope="session")
def fis():
    """Build and return a reusable FIS simulation object."""
    from fuzzy.fis_config import build_fis
    return build_fis()


# ============================================================================ #
# Group 1: FIS tests (no model required, run in ~1s)                          #
# ============================================================================ #

class TestFIS:
    """Tests for the Mamdani Fuzzy Inference System."""

    def test_fis_builds_without_error(self):
        from fuzzy.fis_config import build_fis
        fis = build_fis()
        assert fis is not None

    def test_fis_output_range(self, fis):
        """Severity output must always be in [0, 100]."""
        test_inputs = [
            (0.1, 0.1), (0.5, 0.5), (0.9, 0.9),
            (0.01, 0.99), (0.99, 0.01),
        ]
        for conf, tex in test_inputs:
            fis.input["confidence"] = conf
            fis.input["texture"] = tex
            fis.compute()
            score = fis.output["severity"]
            assert 0.0 <= score <= 100.0, (
                f"Severity {score} out of range for conf={conf}, tex={tex}"
            )

    def test_rule_r1_low_conf_low_tex_is_benign(self, fis):
        """R1: Low confidence + Low texture → Green (benign)."""
        fis.input["confidence"] = 0.1
        fis.input["texture"] = 0.05
        fis.compute()
        assert fis.output["severity"] < 30.0, "R1 should produce Green triage"

    def test_rule_r5_high_conf_high_tex_is_critical(self, fis):
        """R5: High confidence + High texture → Red (critical)."""
        fis.input["confidence"] = 0.92
        fis.input["texture"] = 0.88
        fis.compute()
        assert fis.output["severity"] > 70.0, "R5 should produce Red triage"

    def test_rule_r4_high_conf_low_tex_is_ambiguous(self, fis):
        """
        R4 (the key insight): High CNN confidence on a smooth surface
        (low texture variance) should NOT trigger Red — it should be Yellow.
        This is the 'paint scratch trap' the FIS is designed to catch.
        """
        fis.input["confidence"] = 0.88
        fis.input["texture"] = 0.08   # smooth surface — likely paint scratch
        fis.compute()
        score = fis.output["severity"]
        assert 30.0 <= score < 70.0, (
            f"R4 should produce Yellow (ambiguous), got score={score:.1f}. "
            f"If this is Red, the FIS is triggering false alarms on smooth surfaces."
        )

    def test_rule_r2_low_conf_high_tex_is_ambiguous(self, fis):
        """R2: Low confidence + High texture → Yellow (don't blindly trust low conf)."""
        fis.input["confidence"] = 0.12
        fis.input["texture"] = 0.85
        fis.compute()
        score = fis.output["severity"]
        assert score >= 30.0, (
            f"R2 should produce Yellow or Red, got score={score:.1f}. "
            f"Low confidence on a high-texture image should never auto-clear."
        )

    def test_triage_label_mapping(self):
        """Triage label function correctly maps severity thresholds."""
        from fuzzy.fis_config import triage_label
        assert triage_label(10.0) == "GREEN"
        assert triage_label(29.9) == "GREEN"
        assert triage_label(30.0) == "YELLOW"
        assert triage_label(50.0) == "YELLOW"
        assert triage_label(69.9) == "YELLOW"
        assert triage_label(70.0) == "RED"
        assert triage_label(95.0) == "RED"

    def test_membership_values_output_structure(self):
        """get_membership_values returns correctly structured dict."""
        from fuzzy.fis_config import get_membership_values
        mv = get_membership_values(0.6, 0.4)
        assert "confidence" in mv
        assert "texture" in mv
        assert "universe" in mv
        assert "value" in mv["confidence"]
        assert all(0.0 <= v <= 1.0 for v in [
            mv["confidence"]["low"],
            mv["confidence"]["medium"],
            mv["confidence"]["high"],
            mv["texture"]["low"],
            mv["texture"]["high"],
        ])

    def test_fis_deterministic(self, fis):
        """Same inputs must produce the same output every time."""
        results = []
        for _ in range(5):
            fis.input["confidence"] = 0.65
            fis.input["texture"] = 0.55
            fis.compute()
            results.append(fis.output["severity"])
        assert all(abs(r - results[0]) < 1e-6 for r in results), (
            "FIS output is non-deterministic"
        )

    def test_all_five_rules_smoke(self, fis):
        """Quick smoke test of all 5 rules from the implementation plan."""
        cases = [
            (0.10, 0.08, "GREEN",  "R1: low+low → benign"),
            (0.12, 0.82, "YELLOW", "R2: low+high → ambiguous"),
            (0.50, 0.50, "YELLOW", "R3: medium → ambiguous"),
            (0.88, 0.10, "YELLOW", "R4: high+low → ambiguous (paint scratch trap)"),
            (0.91, 0.87, "RED",    "R5: high+high → critical"),
        ]
        from fuzzy.fis_config import triage_label
        for conf, tex, expected_label, desc in cases:
            fis.input["confidence"] = conf
            fis.input["texture"] = tex
            fis.compute()
            actual = triage_label(fis.output["severity"])
            assert actual == expected_label, (
                f"FAILED {desc}: expected {expected_label}, got {actual} "
                f"(score={fis.output['severity']:.1f})"
            )


# ============================================================================ #
# Group 2: Texture variance tests (no model required)                         #
# ============================================================================ #

class TestTextureVariance:
    """Tests for the Laplacian texture variance feature extractor."""

    def test_smooth_image_low_variance(self, smooth_image_bgr):
        """A uniform gray image should have near-zero texture variance."""
        from pipeline.inference import compute_texture_variance
        var = compute_texture_variance(smooth_image_bgr)
        assert var < 0.1, f"Expected low variance on smooth image, got {var:.4f}"

    def test_scratch_image_higher_variance(self, scratch_image_bgr, smooth_image_bgr):
        """An image with a scratch line should have higher variance than a smooth one."""
        from pipeline.inference import compute_texture_variance
        scratch_var = compute_texture_variance(scratch_image_bgr)
        smooth_var = compute_texture_variance(smooth_image_bgr)
        assert scratch_var > smooth_var, (
            f"Scratch image variance ({scratch_var:.4f}) should exceed "
            f"smooth image variance ({smooth_var:.4f})"
        )

    def test_variance_normalized_range(self, sample_image_bgr):
        """Texture variance must always be in [0, 1]."""
        from pipeline.inference import compute_texture_variance
        var = compute_texture_variance(sample_image_bgr)
        assert 0.0 <= var <= 1.0, f"Variance {var} out of [0,1] range"


# ============================================================================ #
# Group 3: Preprocessing tests (no model required)                            #
# ============================================================================ #

class TestPreprocessing:
    """Tests for image preprocessing."""

    def test_preprocess_output_shape(self, sample_image_bgr):
        """Preprocessed tensor must be shape (1, 3, 224, 224)."""
        from pipeline.inference import preprocess
        out = preprocess(sample_image_bgr)
        assert out.shape == (1, 3, 224, 224), f"Expected (1,3,224,224), got {out.shape}"

    def test_preprocess_output_dtype(self, sample_image_bgr):
        from pipeline.inference import preprocess
        out = preprocess(sample_image_bgr)
        assert out.dtype == np.float32

    def test_preprocess_non_square_image(self):
        """Preprocessing must handle non-224×224 inputs (resize)."""
        from pipeline.inference import preprocess
        img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        out = preprocess(img)
        assert out.shape == (1, 3, 224, 224)


# ============================================================================ #
# Group 4: CNN + full pipeline (requires ONNX model)                         #
# ============================================================================ #

class TestCNNInference:
    """Tests for ONNX CNN inference (requires model file)."""

    def test_cnn_confidence_in_range(self, sample_image_bgr, onnx_model_path):
        """CNN confidence must be a valid probability in [0, 1]."""
        from pipeline.inference import run_cnn
        conf = run_cnn(sample_image_bgr, onnx_model_path)
        assert 0.0 <= conf <= 1.0, f"CNN confidence {conf} out of [0,1]"

    def test_cnn_returns_float(self, sample_image_bgr, onnx_model_path):
        from pipeline.inference import run_cnn
        conf = run_cnn(sample_image_bgr, onnx_model_path)
        assert isinstance(conf, float)

    def test_full_pipeline_returns_valid_label(self, sample_image_bgr, onnx_model_path, tmp_path):
        """Full process_image() should return a valid triage label."""
        # Save synthetic image to tmp file
        img_path = str(tmp_path / "test_image.jpg")
        cv2.imwrite(img_path, sample_image_bgr)

        from pipeline.inference import process_image
        result = process_image(img_path, onnx_model_path, save_overlay=False)

        assert result["triage_label"] in ("GREEN", "YELLOW", "RED")
        assert 0.0 <= result["severity_score"] <= 100.0
        assert 0.0 <= result["cnn_confidence"] <= 1.0
        assert 0.0 <= result["texture_variance"] <= 1.0
        assert result["inference_ms"] > 0

    def test_full_pipeline_result_structure(self, sample_image_bgr, onnx_model_path, tmp_path):
        """process_image() result must contain all expected keys."""
        img_path = str(tmp_path / "test_image2.jpg")
        cv2.imwrite(img_path, sample_image_bgr)

        from pipeline.inference import process_image
        result = process_image(img_path, onnx_model_path, save_overlay=False)

        required_keys = [
            "image_path", "triage_label", "severity_score",
            "cnn_confidence", "texture_variance", "inference_ms"
        ]
        for key in required_keys:
            assert key in result, f"Missing key in result: {key}"

    def test_batch_folder_processing(self, onnx_model_path, tmp_path):
        """process_folder() should handle a folder of images and return a list."""
        # Create 3 synthetic test images
        folder = tmp_path / "test_images"
        folder.mkdir()
        for i in range(3):
            img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            cv2.imwrite(str(folder / f"img_{i}.jpg"), img)

        from pipeline.inference import process_folder
        results = process_folder(str(folder), onnx_model_path, str(tmp_path / "out"))
        assert len(results) == 3
        for r in results:
            assert r["triage_label"] in ("GREEN", "YELLOW", "RED")


# ============================================================================ #
# Group 5: Grad-CAM tests                                                     #
# ============================================================================ #

class TestGradCAM:
    """Tests for Grad-CAM overlay generation."""

    def test_laplacian_overlay_output_shape(self, sample_image_bgr):
        """Overlay must be same H×W as input, 3 channels."""
        from pipeline.gradcam import laplacian_heatmap_overlay
        overlay = laplacian_heatmap_overlay(sample_image_bgr, "YELLOW")
        assert overlay.shape == sample_image_bgr.shape

    def test_laplacian_overlay_all_labels(self, sample_image_bgr):
        """Overlay must work for all three triage labels."""
        from pipeline.gradcam import laplacian_heatmap_overlay
        for label in ("GREEN", "YELLOW", "RED"):
            overlay = laplacian_heatmap_overlay(sample_image_bgr, label)
            assert overlay.shape == sample_image_bgr.shape, f"Failed for label={label}"
            assert overlay.dtype == np.uint8

    def test_apply_gradcam_fallback(self, sample_image_bgr):
        """apply_gradcam_overlay with no model should use Laplacian fallback."""
        from pipeline.gradcam import apply_gradcam_overlay
        overlay = apply_gradcam_overlay(sample_image_bgr, "RED", model=None)
        assert overlay.shape == sample_image_bgr.shape


# ============================================================================ #
# Group 6: Metrics engine (requires ONNX model + synthetic test data)         #
# ============================================================================ #

class TestMetricsEngine:
    """Tests for baseline vs. hybrid metrics comparison."""

    @pytest.fixture
    def synthetic_test_dir(self, tmp_path):
        """Create a minimal synthetic test set with labels.json."""
        benign_img = np.ones((224, 224, 3), dtype=np.uint8) * 160     # smooth gray
        defect_img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)

        labels = {}
        for i in range(5):
            fname = f"benign_{i}.jpg"
            cv2.imwrite(str(tmp_path / fname), benign_img)
            labels[fname] = 0
        for i in range(5):
            fname = f"defect_{i}.jpg"
            cv2.imwrite(str(tmp_path / fname), defect_img)
            labels[fname] = 1

        with open(tmp_path / "labels.json", "w") as f:
            json.dump(labels, f)

        return str(tmp_path)

    def test_load_test_set(self, synthetic_test_dir):
        from pipeline.metrics import load_test_set
        paths, labels = load_test_set(synthetic_test_dir)
        assert len(paths) == 10
        assert labels.count(0) == 5
        assert labels.count(1) == 5

    def test_run_baseline(self):
        """Baseline predictions must be binary 0/1."""
        from pipeline.metrics import run_baseline
        confs = [0.1, 0.3, 0.5, 0.7, 0.9]
        preds = run_baseline(confs, threshold=0.5)
        assert preds == [0, 0, 1, 1, 1]

    def test_run_hybrid_returns_valid_labels(self):
        """Hybrid pipeline must return valid triage labels for all inputs."""
        from pipeline.metrics import run_hybrid
        confs = [0.1, 0.5, 0.9, 0.9, 0.1]
        texs = [0.1, 0.5, 0.9, 0.1, 0.9]
        labels, scores = run_hybrid(confs, texs)
        assert all(l in ("GREEN", "YELLOW", "RED") for l in labels)
        assert all(0.0 <= s <= 100.0 for s in scores)

    def test_hybrid_to_binary(self):
        from pipeline.metrics import hybrid_to_binary
        labels = ["GREEN", "YELLOW", "RED", "GREEN", "RED"]
        binary = hybrid_to_binary(labels)
        assert binary == [0, 1, 1, 0, 1]

    def test_compute_binary_metrics_structure(self):
        """compute_binary_metrics must return all expected keys."""
        from pipeline.metrics import compute_binary_metrics
        y_true = [0, 0, 1, 1, 0, 1]
        y_pred = [0, 1, 1, 0, 0, 1]
        metrics = compute_binary_metrics(y_true, y_pred, "test")
        required = [
            "accuracy", "precision_defect", "recall_defect", "f1_defect",
            "false_positive_rate", "false_negative_rate",
            "true_positives", "true_negatives", "false_positives", "false_negatives",
            "confusion_matrix",
        ]
        for key in required:
            assert key in metrics, f"Missing key: {key}"

    def test_triage_metrics_structure(self):
        """compute_triage_metrics must return all expected keys."""
        from pipeline.metrics import compute_triage_metrics
        labels = ["GREEN", "YELLOW", "RED", "GREEN", "YELLOW"]
        y_true = [0, 1, 1, 0, 0]
        m = compute_triage_metrics(labels, y_true)
        required = [
            "total_images", "green_count", "yellow_count", "red_count",
            "auto_clear_pct", "human_review_pct", "escalation_catch_rate",
        ]
        for key in required:
            assert key in m, f"Missing key: {key}"

    def test_triage_metrics_counts_sum(self):
        from pipeline.metrics import compute_triage_metrics
        labels = ["GREEN", "YELLOW", "RED", "GREEN", "YELLOW"]
        y_true = [0, 1, 1, 0, 0]
        m = compute_triage_metrics(labels, y_true)
        assert m["green_count"] + m["yellow_count"] + m["red_count"] == m["total_images"]

    def test_r4_does_not_auto_clear_high_conf_smooth(self):
        """
        End-to-end test of Rule R4:
        A high-confidence CNN score on a SMOOTH image (low texture) must NOT
        produce a GREEN (auto-cleared) result. This is the 'paint scratch trap'.
        """
        from pipeline.metrics import run_hybrid
        from pipeline.metrics import hybrid_to_binary
        # High confidence, very low texture = smooth surface, likely overconfident
        labels, scores = run_hybrid([0.88], [0.05])
        assert labels[0] != "GREEN", (
            f"R4 FAILURE: high-conf + low-texture produced GREEN (auto-clear). "
            f"Score was {scores[0]:.1f}. This is the overconfidence trap!"
        )

    def test_full_metrics_pipeline(self, synthetic_test_dir, onnx_model_path, tmp_path):
        """Integration test: full metrics run on synthetic data produces output files."""
        from pipeline.metrics import (
            load_test_set, run_cnn_batch, run_baseline, run_hybrid,
            hybrid_to_binary, compute_binary_metrics, compute_triage_metrics,
        )
        paths, y_true = load_test_set(synthetic_test_dir)
        confs, texs = run_cnn_batch(paths, onnx_model_path)
        baseline_preds = run_baseline(confs)
        triage_labels, scores = run_hybrid(confs, texs)
        hybrid_preds = hybrid_to_binary(triage_labels)
        b_metrics = compute_binary_metrics(y_true, baseline_preds, "baseline")
        h_metrics = compute_binary_metrics(y_true, hybrid_preds, "hybrid")
        t_metrics = compute_triage_metrics(triage_labels, y_true)

        assert 0.0 <= b_metrics["accuracy"] <= 1.0
        assert 0.0 <= h_metrics["accuracy"] <= 1.0
        assert t_metrics["total_images"] == 10


# ============================================================================ #
# Group 7: FIS visualizer (generates plots, checks no crash)                  #
# ============================================================================ #

class TestFISVisualizer:
    """Tests for FIS visualization functions."""

    def test_membership_plot_runs(self, tmp_path):
        from fuzzy.fis_visualizer import plot_all_membership_functions
        import matplotlib.pyplot as plt
        path = str(tmp_path / "mf.png")
        fig = plot_all_membership_functions(save_path=path)
        assert Path(path).exists()
        plt.close(fig)

    def test_severity_heatmap_runs(self, tmp_path):
        from fuzzy.fis_visualizer import plot_severity_heatmap
        import matplotlib.pyplot as plt
        path = str(tmp_path / "heatmap.png")
        fig = plot_severity_heatmap(save_path=path)
        assert Path(path).exists()
        plt.close(fig)

    def test_inference_walkthrough_r4(self, tmp_path):
        """R4 walkthrough (the demo plot) must generate without error."""
        from fuzzy.fis_visualizer import plot_inference_walkthrough
        import matplotlib.pyplot as plt
        path = str(tmp_path / "walkthrough.png")
        fig = plot_inference_walkthrough(0.85, 0.10, save_path=path)
        assert Path(path).exists()
        plt.close(fig)


# ============================================================================ #
# Group 8: Lambda handler (local mock, no AWS)                               #
# ============================================================================ #

class TestLambdaHandlerMock:
    """
    Test the Lambda handler logic locally using a mock S3 event.
    Uses moto (AWS mock library) — no real AWS calls made.

    Install: pip install moto[s3,dynamodb]
    """

    @pytest.fixture(autouse=True)
    def check_moto(self):
        try:
            import moto
        except ImportError:
            pytest.skip("moto not installed. Run: pip install 'moto[s3,dynamodb]'")

    def test_handler_processes_mock_s3_event(self, tmp_path, onnx_model_path):
        """
        Full Lambda handler test with mocked AWS services.
        Uploads a real image to mock S3, fires a mock event, checks DynamoDB.
        """
        import boto3
        from moto import mock_aws
        import importlib, sys

        # Create a test image file
        img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        img_path = str(tmp_path / "test_aircraft.jpg")
        cv2.imwrite(img_path, img)

        RAW_BUCKET = "test-raw-bucket"
        RESULTS_BUCKET = "test-results-bucket"
        S3_KEY = "uploads/TAIL-001/20260923/abc123_test.jpg"
        TABLE_NAME = "AeroInspectionResults"

        @mock_aws
        def run_test():
            # Set up mock AWS resources
            session = boto3.Session(region_name="us-east-1")
            s3 = session.client("s3", region_name="us-east-1")
            dynamodb = session.resource("dynamodb", region_name="us-east-1")

            s3.create_bucket(Bucket=RAW_BUCKET)
            s3.create_bucket(Bucket=RESULTS_BUCKET)

            # Upload model to mock S3 (Lambda downloads it)
            with open(onnx_model_path, "rb") as f:
                s3.upload_fileobj(f, RAW_BUCKET, "models/mobilenetv3_aero.onnx")

            # Upload test image
            with open(img_path, "rb") as f:
                s3.upload_fileobj(f, RAW_BUCKET, S3_KEY)

            # Create DynamoDB table
            dynamodb.create_table(
                TableName=TABLE_NAME,
                KeySchema=[
                    {"AttributeName": "image_id", "KeyType": "HASH"},
                    {"AttributeName": "aircraft_id", "KeyType": "RANGE"},
                ],
                AttributeDefinitions=[
                    {"AttributeName": "image_id", "AttributeType": "S"},
                    {"AttributeName": "aircraft_id", "AttributeType": "S"},
                ],
                BillingMode="PAY_PER_REQUEST",
            )

            # Set env vars and re-import handler
            os.environ["RESULTS_BUCKET"] = RESULTS_BUCKET
            os.environ["RAW_BUCKET"] = RAW_BUCKET
            os.environ["DYNAMODB_TABLE"] = TABLE_NAME
            os.environ["TRIAGE_GREEN_THRESHOLD"] = "30"
            os.environ["TRIAGE_RED_THRESHOLD"] = "70"
            os.environ["AWS_DEFAULT_REGION"] = "us-east-1"

            # Remove cached module to force re-import with new env vars
            if "aws.lambda.handler" in sys.modules:
                del sys.modules["aws.lambda.handler"]

            # Import and call handler
            # We can't import "aws.lambda.handler" directly (lambda is a keyword)
            import importlib.util
            spec = importlib.util.spec_from_file_location(
                "handler", "deploy/aws/lambda/handler.py"
            )
            handler_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(handler_module)

            mock_event = {
                "Records": [{
                    "s3": {
                        "bucket": {"name": RAW_BUCKET},
                        "object": {"key": S3_KEY},
                    }
                }]
            }

            response = handler_module.handler(mock_event, {})
            assert response["statusCode"] == 200

            body = json.loads(response["body"])
            assert "triage_label" in body
            assert body["triage_label"] in ("GREEN", "YELLOW", "RED")

            # Check DynamoDB record was written
            table = dynamodb.Table(TABLE_NAME)
            result = table.get_item(
                Key={"image_id": body["image_id"], "aircraft_id": "TAIL-001"}
            )
            assert "Item" in result

        run_test()

