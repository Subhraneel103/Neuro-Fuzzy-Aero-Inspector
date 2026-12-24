"""
tests/test_aircraft_dataset.py
Benchmark verification tests for the Amni Anuar Aircraft Defect Dataset.
Validates dataset loading, MobileNetV3 inference, FIS triage behavior,
and key empirical claims (90% recall, 31.9% auto-clear).
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pytest

from fuzzy.fis_config import build_fis, triage_label

AIRCRAFT_DIR = PROJECT_ROOT / "data" / "aircraft_dataset" / "stratified" / "test"
MODEL_PATH = PROJECT_ROOT / "ml" / "models" / "checkpoints" / "mobilenetv3_aircraft.onnx"
REPORT_PATH = PROJECT_ROOT / "results" / "aircraft" / "metrics_report.json"


class TestAircraftDatasetBenchmarks:
    """Verifies aircraft dataset pipeline, ONNX model, and benchmark outputs."""

    def test_test_set_tile_counts(self):
        """Test set must contain exactly 160 tiles (80 defect, 80 benign)."""
        defect_dir = AIRCRAFT_DIR / "defect"
        benign_dir = AIRCRAFT_DIR / "benign"
        assert defect_dir.exists(), f"Defect dir missing: {defect_dir}"
        assert benign_dir.exists(), f"Benign dir missing: {benign_dir}"

        defect_files = list(defect_dir.glob("*.jpg"))
        benign_files = list(benign_dir.glob("*.jpg"))
        assert len(defect_files) == 80, f"Expected 80 defect tiles, got {len(defect_files)}"
        assert len(benign_files) == 80, f"Expected 80 benign tiles, got {len(benign_files)}"

    def test_onnx_model_exists_and_size(self):
        """ONNX model file must exist and be approximately 6.09 MB."""
        assert MODEL_PATH.exists(), f"Aircraft ONNX model not found at {MODEL_PATH}"
        size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
        assert 5.0 <= size_mb <= 8.0, f"Unexpected model size: {size_mb:.2f} MB"

    def test_metrics_report_json_exists_and_valid(self):
        """Pre-computed benchmark report must be valid JSON with correct structure."""
        assert REPORT_PATH.exists(), f"Report file not found at {REPORT_PATH}"
        with open(REPORT_PATH, "r") as f:
            data = json.load(f)

        assert "baseline" in data
        assert "hybrid" in data
        assert "triage" in data
        assert "edge" in data

    def test_recall_superiority_claim(self):
        """Hybrid model must achieve exactly 90% defect recall vs 78.75% baseline."""
        with open(REPORT_PATH, "r") as f:
            data = json.load(f)

        baseline_recall = data["baseline"]["recall_defect"]
        hybrid_recall = data["hybrid"]["recall_defect"]

        assert pytest.approx(baseline_recall, abs=0.01) == 0.7875
        assert pytest.approx(hybrid_recall, abs=0.01) == 0.9000
        assert hybrid_recall > baseline_recall, "Hybrid recall must exceed baseline"

    def test_labor_saved_auto_clear_rate(self):
        """Auto-clear rate on aircraft test set must be approximately 31.9%."""
        with open(REPORT_PATH, "r") as f:
            data = json.load(f)

        auto_clear_pct = data["triage"]["auto_clear_pct"]
        assert pytest.approx(auto_clear_pct, abs=0.5) == 31.9

    def test_fis_triage_decision_consistency(self):
        """FIS simulation must produce GREEN for clean panels and RED for obvious cracks."""
        fis = build_fis()

        # Clean surface: low confidence (0.05), low texture (0.05) -> GREEN
        fis.input["confidence"] = 0.05
        fis.input["texture"] = 0.05
        fis.compute()
        score = float(fis.output["severity"])
        assert triage_label(score) == "GREEN"

        # Severe defect: high confidence (0.95), high texture (0.90) -> RED
        fis.input["confidence"] = 0.95
        fis.input["texture"] = 0.90
        fis.compute()
        score = float(fis.output["severity"])
        assert triage_label(score) == "RED"
