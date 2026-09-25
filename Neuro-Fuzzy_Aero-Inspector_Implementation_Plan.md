# Neuro-Fuzzy Aero-Inspector — POC Implementation Plan
**Team Hikari | Tata Technologies InnoVent | Stage 2: Virtual POC Presentation**

> Context: You've cleared Stage 1 (top 108 of 7000+ submissions on concept). Stage 2 judges expect a *working* Proof of Concept with video/photo evidence, not just slides. This plan is built to get you there and to make your POC hard to argue with.

---

## 1. Scope the demo ruthlessly

Don't attempt the full "1,000,000-aircraft fleet, OTA-updated, cloud-eliminating platform" from the deck for the POC. Build **one tight, working slice**:

> Image in → CNN feature extraction → Fuzzy triage (Green/Yellow/Red) → dashboard output, running fully offline, backed by real measured numbers.

Everything broader (fleet scaling, OTA updates, global rollout) stays in the deck as roadmap. A narrow POC that fully works beats a broad one that's hand-wavy in the middle.

---

## 2. Data plan

Real aerospace-specific defect data is scarce, so blend three sources:

- **Roboflow Universe** (aerospace-specific, small but real):
  - `aircraft_skin_defects` — 372 real aircraft photos, 5 classes: Crack, Dent, Scratch, Paint-peel-off, Missing-head (rivets/fasteners)
  - `Aircraft_Defect`, `aircraftdamge2` — Crack / Scratch / Dent / Corrosion community datasets
  - Use these as your **core validation/test set** since they're aerospace-authentic.
- **Adjacent metal-surface datasets for pretraining/transfer**: NEU steel surface defect database, SDNET2018 (concrete cracks) — textures transfer reasonably well to sheet metal for feature learning.
- **Your own photos (highest-value source)**: 100–200 shots of scratched/dented sheet metal, rivets, painted panels, or a model aircraft if accessible. Judges can tell self-collected data from a stock download — it directly backs your "we understand real-world material ambiguity" narrative, the same way the IISc M.Tech thesis dataset was built from scratch because no good public set existed.
- **Augmentation**: rotation, brightness/contrast jitter, synthetic scratch overlays via OpenCV line-drawing on benign patches, for class balance. Label these explicitly as augmented if asked.

---

## 3. Model layer

- **Backbone**: MobileNetV3-Small, ImageNet-pretrained. Fine-tune the classifier head first (fast, avoids overfitting on a small dataset); unfreeze the last few blocks later if time/data allow.
- **Output raw softmax confidence**, not just argmax — the entire hybrid pitch depends on passing graded uncertainty into the fuzzy layer, not a binary label.
- **Loss**: focal loss or class weighting — expect heavy imbalance (far more "benign" than "critical").
- **Held-out test set**: keep 40–60 images untouched during training. This is what makes your evaluation numbers credible instead of invented.

---

## 4. The Fuzzy Inference System (your key differentiator — make it concrete)

**Inputs:**
- `cnn_confidence` (0–1): softmax score for "defect" — fuzzy sets Low / Medium / High
- `texture_variance` (classical CV feature, e.g. local Laplacian variance or edge density): fuzzy sets Low / High. This second signal is what makes the system genuinely quantify ambiguity instead of relabeling one number — and it's what demos the "paint scratch vs. crack" distinction from your deck.

**Output:** `severity_score` (0–100), fuzzy sets Benign / Ambiguous / Critical, defuzzified via centroid.
Thresholds: <30 → Green (auto-clear), 30–70 → Yellow (human review), >70 → Red (ground/inspect).

**Starting rule base** (tune against your validation set):

| Rule | Confidence | Texture Variance | → Severity |
|---|---|---|---|
| R1 | Low | Low | Benign |
| R2 | Low | High | Ambiguous *(don't blindly trust low confidence)* |
| R3 | Medium | any | Ambiguous |
| R4 | High | Low | Ambiguous *("AI overconfident on a harmless scratch" case)* |
| R5 | High | High | Critical |

```python
import numpy as np
import skfuzzy as fuzz
import skfuzzy.control as ctrl

confidence = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'confidence')
texture    = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'texture')
severity   = ctrl.Consequent(np.arange(0, 101, 1), 'severity')

# define membership functions (trimf/trapmf) for each, then build rules R1–R5
system = ctrl.ControlSystem([rule1, rule2, rule3, rule4, rule5])
sim = ctrl.ControlSystemSimulation(system)
```

Small enough to build in a day — gives you a real, demoable artifact instead of just a diagram.

---

## 5. Dashboard design (Streamlit, fully offline)

- Grid of images, auto color-coded Green/Yellow/Red as they're processed.
- **Click any image → show the actual fuzzy membership plot** (triangle/trapezoid curves) with a marker at that image's confidence + texture values. This turns "ambiguity-aware detection" into something judges *see* instantly — your single highest-impact visual.
- **Grad-CAM overlay** on flagged images. Show a real crack and a paint scratch side by side with similarly high CNN confidence but different heatmap/texture signatures — the fuzzy layer correctly separates them.
- **Summary panel**: pie of Green/Yellow/Red counts, plus a **baseline comparison** — run the same test images through a plain binary-threshold classifier and show how many it would wrongly clear (false negatives) or wrongly ground (false positives) vs. your hybrid system.

---

## 6. Prove the offline/edge claim — don't just assert it

- Convert the trained model to **TFLite or ONNX**.
- Benchmark inference latency on a plain laptop **CPU only, no GPU**.
- **Turn off wifi during the demo/recording.** This single act proves "infrastructure-agnostic, works anywhere" far better than any slide bullet.

---

## 7. Metrics table — what to measure and why it matters commercially

### A. Model quality

| Metric | What it measures | Business benefit |
|---|---|---|
| Accuracy | Overall % correct | Baseline credibility number (weak alone — "benign" dominates the data) |
| Precision (per class, esp. Critical) | Of flagged-Critical, how many really are | Maps to **unnecessary groundings avoided** — every false Critical is a real flight delayed for nothing |
| Recall / Sensitivity (esp. Critical) | Of actual criticals, how many caught | Maps to **catastrophic failure risk avoided** — every miss is a potential structural failure |
| F1-score | Balance of precision & recall | Shows the model wasn't tuned to game one metric — engineering maturity signal |
| Confusion matrix | Where mistakes cluster (e.g., scratch↔crack) | Visual proof the "material ambiguity" problem is real and was measured |

### B. Triage-specific (where the fuzzy layer earns its keep)

| Metric | What it measures | Business benefit |
|---|---|---|
| % Auto-cleared (Green) | Share needing zero human review | Direct **labor-hour savings** — core ROI number |
| % Flagged for review (Yellow) | Share routed to an expert | Shows **efficient allocation of scarce expert time** |
| Escalation catch rate | % of the *binary baseline's* false negatives that fuzzy triage instead flags Yellow/Red | Strongest number you have — turns "prevents catastrophic risk" into a measured percentage |
| False alarm reduction vs. baseline | Drop in false-Critical flags vs. binary threshold | Operationalizes "reduces unnecessary groundings" as a real number |

### C. Edge/deployment

| Metric | What it measures | Business benefit |
|---|---|---|
| Inference latency (ms/image), CPU only | Real-world speed, no GPU/cloud | Proves feasibility for **remote hangars/airfields** with modest hardware |
| Model size after quantization (MB) | Footprint after TFLite/ONNX conversion | Backs the "<1% of MRO cost, mass-produced hardware" claim with a number |
| Throughput (images/min) | Processing rate | Ties to **fleet scaling economics** — the "10 to 1,000,000 aircraft" claim needs a real per-image cost/time |

### D. The one sentence that carries your whole pitch

> "On our test set, this pipeline lets a mechanic skip manual review on **X%** of routine images while still catching **Y%** of the cases a standard pass/fail model would have missed."

Fill in real X/Y from your held-out test set. That sentence, backed by numbers, is stronger than any adjective-laden slide.

---

## 8. Demo video script (2–3 min)

1. Images being captured/loaded (phone/drone footage of your own photographed panels)
2. **Wifi off** — pipeline runs locally, dashboard populates live
3. Zoom into one ambiguous case: baseline model gets it wrong → your fuzzy system correctly flags Yellow, membership plot on screen
4. Grad-CAM overlay comparison (real crack vs. paint scratch)
5. End on the metrics table / baseline-vs-hybrid comparison card

---

## 9. Suggested timeline

| Week | Focus |
|---|---|
| 1 | Data collection (own photos + Roboflow sets) + labeling; MobileNetV3 baseline training |
| 2 | Fuzzy system design, rule tuning against validation set, pipeline integration |
| 3 | Streamlit dashboard, Grad-CAM, TFLite conversion + offline benchmark, baseline-vs-hybrid evaluation |
| 4 | Polish, record demo video, rehearse Q&A on FIS design choices and metrics |

---

## 10. What separates a winner from #109

Every strong team at this stage will pitch "hybrid AI + edge deployment." Harder to fake:
- A live offline demo that doesn't crash
- One genuinely well-explained ambiguous case caught correctly, shown live
- Real (even if small) measured numbers instead of round marketing figures
- Photos/data collected yourselves, not a generic Kaggle set

Judges have seen hundreds of "fuzzy logic solves overconfidence" slides. They haven't seen hundreds of teams show the actual membership function plot lighting up in real time.
