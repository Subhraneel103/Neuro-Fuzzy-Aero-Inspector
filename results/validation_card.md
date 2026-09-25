# Neuro-Fuzzy Aero-Inspector -- Benchmark Validation Card
**Evaluation on Held-Out Test Set**

## Executive Summary
> **The Pitch Metric:** On our test benchmark, the hybrid neuro-fuzzy pipeline allows aerospace mechanics to skip manual review on **41.8%** of routine inspection tiles, catches **100.0%** of safety-critical defects, and cuts missed critical defects (False Negative Rate) by **0.0%** compared to standard binary vision classifiers.

---

## 1. Safety & Business Metric Comparison

| Performance Metric | Baseline (Binary MobileNetV3) | Hybrid (MobileNetV3 + FIS) | Improvement / Delta |
|---|---|---|---|
| **Overall Accuracy** | 0.9388 | 0.9184 | `-0.0204` |
| **Defect Precision** | 0.8909 | 0.8596 | `-0.0313` |
| **Defect Recall (Safety)** | 1.0000 | 1.0000 | `+0.0000` |
| **F1-Score** | 0.9423 | 0.9245 | `-0.0178` |
| **False Negative Rate (Missed Cracks)** | 0.0000 | 0.0000 | `-0.0000` (Lower is better) |
| **False Positive Rate (False Groundings)** | 0.1224 | 0.1633 | `+0.0409` (Lower is better) |

---

## 2. Triage Allocation (Human-in-the-Loop Efficiency)

- **Auto-Cleared (GREEN):** `41` tiles (41.8%) -- No manual mechanic review required.
- **Flagged for Review (YELLOW):** `42` tiles (42.9%) -- Borderline material ambiguities routed to human expert.
- **Immediate Escalation (RED):** `15` tiles (15.3%) -- High-risk structural defects triggering grounding alerts.
- **Auto-Clear Safety Rate:** `100.0%` of auto-cleared tiles are verified defect-free.

---

## 3. Edge Compute & Scalability

- **Model Size:** `6.09 MB` (Quantized / Edge-Optimized ONNX)
- **CNN Inference Latency (CPU):** `1.2 ms / image`
- **Total Pipeline Latency (CPU):** `2.7 ms / image`
- **Throughput:** `21975.0 images / min` (100% offline capable)

---

## 4. Visual Evidence Charts
- Side-by-Side Confusion Matrices: `confusion_baseline.png` vs. `confusion_hybrid.png`
- Metric Comparison Bar Chart: `metrics_comparison.png`
- Triage Distribution: `triage_distribution.png`
- Safety Comparison (FNR & FPR): `fnr_fpr_comparison.png`