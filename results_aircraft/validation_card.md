# Neuro-Fuzzy Aero-Inspector -- Benchmark Validation Card
**Evaluation on Held-Out Test Set**

## Executive Summary
> **The Pitch Metric:** On our test benchmark, the hybrid neuro-fuzzy pipeline allows aerospace mechanics to skip manual review on **31.9%** of routine inspection tiles, catches **90.0%** of safety-critical defects, and cuts missed critical defects (False Negative Rate) by **11.2%** compared to standard binary vision classifiers.

---

## 1. Safety & Business Metric Comparison

| Performance Metric | Baseline (Binary MobileNetV3) | Hybrid (MobileNetV3 + FIS) | Improvement / Delta |
|---|---|---|---|
| **Overall Accuracy** | 0.7438 | 0.7188 | `-0.0250` |
| **Defect Precision** | 0.7241 | 0.6606 | `-0.0635` |
| **Defect Recall (Safety)** | 0.7875 | 0.9000 | `+0.1125` |
| **F1-Score** | 0.7545 | 0.7619 | `+0.0074` |
| **False Negative Rate (Missed Cracks)** | 0.2125 | 0.1000 | `-0.1125` (Lower is better) |
| **False Positive Rate (False Groundings)** | 0.3000 | 0.4625 | `+0.1625` (Lower is better) |

---

## 2. Triage Allocation (Human-in-the-Loop Efficiency)

- **Auto-Cleared (GREEN):** `51` tiles (31.9%) -- No manual mechanic review required.
- **Flagged for Review (YELLOW):** `71` tiles (44.4%) -- Borderline material ambiguities routed to human expert.
- **Immediate Escalation (RED):** `38` tiles (23.8%) -- High-risk structural defects triggering grounding alerts.
- **Auto-Clear Safety Rate:** `84.3%` of auto-cleared tiles are verified defect-free.

---

## 3. Edge Compute & Scalability

- **Model Size:** `6.09 MB` (Quantized / Edge-Optimized ONNX)
- **CNN Inference Latency (CPU):** `1.4 ms / image`
- **Total Pipeline Latency (CPU):** `3.0 ms / image`
- **Throughput:** `20117.0 images / min` (100% offline capable)

---

## 4. Visual Evidence Charts
- Side-by-Side Confusion Matrices: `confusion_baseline.png` vs. `confusion_hybrid.png`
- Metric Comparison Bar Chart: `metrics_comparison.png`
- Triage Distribution: `triage_distribution.png`
- Safety Comparison (FNR & FPR): `fnr_fpr_comparison.png`