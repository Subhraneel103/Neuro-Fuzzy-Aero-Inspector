<div align="center">

# ✈️ Neuro-Fuzzy Aero-Inspector

### Hybrid Intelligence Pipeline for Aircraft Surface Defect Detection

**Team Hikari · Tata Innovent 2026 Hackathon**
**Track: Edge AI for Intelligent Inspection & Defect Detection**

[![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange?style=flat-square&logo=pytorch)](https://pytorch.org)
[![AWS](https://img.shields.io/badge/AWS-S3%20%7C%20Lambda%20%7C%20ECR%20%7C%20DynamoDB%20%7C%20App%20Runner-FF9900?style=flat-square&logo=amazon-aws)](https://aws.amazon.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.x-FF4B4B?style=flat-square&logo=streamlit)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

</div>

---

## 🚨 The Problem: Aviation's Overconfidence Trap

Every year, the global aviation MRO (Maintenance, Repair & Overhaul) industry spends over **$100 billion** on aircraft surface inspection. Current AI-assisted inspection systems share a fundamental flaw: they force a **binary Pass/Fail verdict** on every defect candidate — regardless of how ambiguous the evidence is.

This creates two catastrophic failure modes:

| Failure Mode | What happens | Real-world consequence |
|---|---|---|
| **False Negative** | A micro-crack is confidently classified as "benign paint scratch" | Structural failure risk — aircraft flies with an undetected safety-critical defect |
| **False Positive** | A harmless paint blemish triggers a "Critical Defect" alert | Unnecessary grounding — aircraft sits idle for 12–48 hours, costing $50K–$200K per incident |

**Why does this happen?** Standard CNNs apply a softmax + threshold cutoff to produce their verdict. The math is crisp, but the real world isn't. A 60% confidence score for "defect" looks exactly the same to a binary classifier whether the image is a genuine micro-crack or a lighting artifact on a painted rivet. **The classifier has no way to express "I'm not sure."**

This is the **Overconfidence Trap** — and it's what Neuro-Fuzzy Aero-Inspector is designed to eliminate.

---

## 💡 Our Solution: Neuro-Fuzzy Aero-Inspector

Neuro-Fuzzy Aero-Inspector is a **hybrid intelligence pipeline** that fuses a lightweight vision model with a human-like Fuzzy Logic controller. Instead of forcing an uncertain AI verdict into a binary label, we route the raw neural uncertainty through a **Mamdani-type Fuzzy Inference System (FIS)** that mirrors the way an experienced aircraft mechanic actually reasons: *in degrees of certainty*.

```
High-res Image
      │
      ▼
MobileNetV3 CNN ──► Raw Softmax Logits + Texture Variance
                              │
                              ▼
              ┌───── Fuzzy Inference System ─────┐
              │  Fuzzify → Apply Rules → Defuzzify│
              │  "Is the evidence ambiguous?"      │
              └──────────────────────────────────-┘
                              │
              ┌───────────────┼────────────────┐
              ▼               ▼                ▼
         🟢 GREEN        🟡 YELLOW          🔴 RED
       Auto-Clear      Human Review    Immediate Alert
       (~90% load)    (Expert queue)  (Ground aircraft)
```

The system speaks in **three triage bands** — not binary — and the Fuzzy Logic layer is the mechanism that earns that nuance.

---

## 🔬 How It Works

### Stage 1 — Feature Extraction (MobileNetV3)
A MobileNetV3-Small backbone (ImageNet-pretrained, fine-tuned on aerospace defect data) processes each image patch and outputs:
- `cnn_confidence` — softmax probability for the "defect" class (0–1)
- `texture_variance` — Laplacian variance of the patch (classical CV feature capturing edge density / crack-like sharpness)

Critically, we **do not threshold** the output here. The raw, unresolved confidence score is passed forward.

### Stage 2 — Fuzzy Inference System (Core Innovation)
A custom **Mamdani-type FIS** with two input variables and one output:

**Membership functions:**
```
cnn_confidence:   [Low]──────[Medium]──────[High]
texture_variance: [Low]────────────────────[High]
severity_score:   [Benign]──[Ambiguous]──[Critical]
```

**Rule base (5 rules):**
| Rule | CNN Confidence | Texture Variance | → Severity |
|---|---|---|---|
| R1 | Low | Low | Benign |
| R2 | Low | High | **Ambiguous** ← "don't blindly trust low confidence" |
| R3 | Medium | Any | Ambiguous |
| R4 | High | Low | **Ambiguous** ← "AI overconfident on harmless scratch" |
| R5 | High | High | Critical |

Rule R4 is the key insight: **a high-confidence CNN on a low-texture-variance image is likely overconfident on a paint scratch** — the fuzzy system correctly routes this to human review instead of triggering a false alarm.

**Output mapping:**
- Defuzzified score < 30 → 🟢 **Green** (auto-clear, no human needed)
- Score 30–70 → 🟡 **Yellow** (flag for mechanic review)
- Score > 70 → 🔴 **Red** (immediate escalation, ground aircraft)

### Stage 3 — Autonomous Triage & Dashboard
A Streamlit dashboard acts as a **digital twin** of the aircraft under inspection:
- Live color-coded grid of all inspection patches
- Clickable fuzzy membership plots — judges and mechanics *see* the uncertainty quantification in real time
- Grad-CAM overlays showing what the CNN actually looked at
- Human mechanic confirm/override workflow for Yellow cases

---

## 🆕 What Makes This Novel

### 1. Ambiguity as a First-Class Output
No existing commercial aircraft inspection system produces "I don't know" as a valid output. Neuro-Fuzzy Aero-Inspector does — via the Yellow triage band, backed by a mathematically rigorous FIS, not a heuristic.

### 2. Two-Signal Uncertainty Quantification
Most neural-fuzzy hybrid systems fuzzify a single confidence score. We use **two independent signals** — CNN softmax confidence (learned features) AND texture variance (classical CV, model-agnostic) — which lets the FIS detect the "high confidence, smooth surface → probably a paint scratch" case that pure neural approaches miss (Rule R4).

### 3. Edge-Native, Cloud-Enhanced Architecture
The entire inference pipeline runs **fully offline** on commodity x86/ARM hardware. AWS services (S3, Lambda, DynamoDB, App Runner) provide optional fleet-scale storage and querying without being on the critical path — the system works in a remote hangar with zero internet connectivity.

### 4. Human-in-the-Loop by Design
Rather than treating human review as a fallback for AI failures, the architecture treats it as a **first-class workflow** for genuinely ambiguous cases. The FIS routes ~10% of borderline findings to expert review with ranked priority — converting inspection from a reactive model to a proactive triage workflow.

### 5. Interpretable by Construction
The fuzzy membership plots and rule base are fully human-readable. An aviation regulator can audit *why* a specific image was flagged — without needing to reverse-engineer a neural network's internal representations.

---

## 🏗️ Architecture

### Full System Architecture (AWS-Enhanced)

```
┌─────────────────────────────────────────────────────────────────────┐
│                     AIRFIELD / HANGAR                               │
│                                                                     │
│  [Drone / Sensor] ──► [Local Ground Station]                        │
│                              │                                      │
│                    ┌─────────▼──────────┐                           │
│                    │  Offline Pipeline   │  ◄── Primary mode        │
│                    │  CNN + FIS + Dash   │                           │
│                    └─────────────────────┘                           │
└─────────────────────────────┬───────────────────────────────────────┘
                              │ Optional cloud sync (when connected)
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                         AWS CLOUD LAYER                             │
│                                                                     │
│  ┌─────────────┐    ┌──────────────┐    ┌───────────────────────┐  │
│  │  S3 Raw     │───►│  Lambda      │───►│  S3 Results           │  │
│  │  Bucket     │    │  (ECR Image) │    │  Bucket               │  │
│  │  (uploads)  │    │  CNN + FIS   │    │  (JSON + annotated)   │  │
│  └─────────────┘    └──────┬───────┘    └───────────────────────┘  │
│                            │                                        │
│                            ▼                                        │
│                    ┌───────────────┐                                │
│                    │  DynamoDB     │                                │
│                    │  Triage Log   │                                │
│                    └───────┬───────┘                                │
│                            │                                        │
│                            ▼                                        │
│                    ┌───────────────┐                                │
│                    │  App Runner   │                                │
│                    │  (Dashboard)  │◄─── Mechanic browser UI       │
│                    └───────────────┘                                │
└─────────────────────────────────────────────────────────────────────┘
```

### AWS Services

| Service | Role in Pipeline |
|---|---|
| **Amazon S3** | Two buckets: `neuro-fuzzy-raw/` (drone images in) and `neuro-fuzzy-results/` (triage JSON + annotated images out) |
| **Amazon ECR** | Container registry for two Docker images: inference container (Lambda) and dashboard container (App Runner) |
| **AWS Lambda** | Serverless inference: S3 `ObjectCreated` event → CNN forward pass → FIS triage → write to S3 + DynamoDB. Scales to zero cost when idle |
| **Amazon DynamoDB** | Persistent, queryable triage log with GSIs for querying by aircraft ID or triage label across a whole fleet |
| **AWS App Runner** | Auto-scaling Streamlit dashboard deployment — queries DynamoDB live, fetches images from S3, handles mechanic review workflow |

---

## 📊 Validation: Baseline vs. Hybrid Pipeline

We validate by running **two pipelines on the same held-out test set**:

| Pipeline | Description |
|---|---|
| **Baseline** | MobileNetV3 + binary 0.5 softmax threshold → PASS/FAIL |
| **Hybrid (Ours)** | MobileNetV3 + Mamdani FIS → GREEN / YELLOW / RED |

### Metrics Computed

#### A. Model Quality
| Metric | Baseline | Hybrid | Improvement |
|---|---|---|---|
| Accuracy | — | — | — |
| Precision (Critical) | — | — | — |
| Recall / Sensitivity (Critical) | — | — | ↑ **Key metric** |
| F1-Score (Critical) | — | — | — |
| Confusion Matrix | Plotted | Plotted | Side-by-side |

#### B. Triage Performance
| Metric | Baseline | Hybrid | Improvement |
|---|---|---|---|
| False Negative Rate (missed criticals) | — | — | ↓ **Prevents failures** |
| False Positive Rate (unnecessary groundings) | — | — | ↓ **Saves \$\$\$** |
| % Auto-Cleared (no human review needed) | 100% (all binary) | ~90% | Efficient allocation |
| Escalation Catch Rate | — | — | ↑ Key differentiator |

#### C. Edge / Deployment
| Metric | Baseline | Hybrid |
|---|---|---|
| Inference Latency (CPU only, ms/image) | — | — |
| ONNX Model Size (MB) | — | — |
| Throughput (images/min) | — | — |

> Results will be filled in from the held-out test set. The headline pitch:
> *"Our hybrid pipeline lets a mechanic skip manual review on **X%** of routine images while still catching **Y%** of the cases a standard pass/fail model would have silently missed — reducing unnecessary groundings by **Z%**."*

---

## 🗂️ Repository Structure

```
neuro-fuzzy-aero-inspector/
├── data/
│   ├── raw/                         # Raw aerospace surface images
│   ├── processed/                   # Preprocessed patches + labels
│   └── splits/                      # train/val/test CSVs
├── models/
│   ├── train_mobilenetv3.py         # Training script (Colab/local GPU)
│   ├── export_onnx.py               # Export to ONNX for edge + Lambda
│   └── checkpoints/                 # Saved .pt model weights
├── fuzzy/
│   ├── fis_config.py                # Mamdani FIS: membership fns + rules
│   └── fis_visualizer.py            # Membership plot utilities
├── pipeline/
│   ├── inference.py                 # Local offline: CNN → FIS → triage
│   ├── gradcam.py                   # Grad-CAM overlay generator
│   └── metrics.py                   # Baseline vs. hybrid comparison engine
├── aws/
│   ├── lambda/
│   │   ├── handler.py               # Lambda entrypoint (S3 → DynamoDB)
│   │   ├── Dockerfile               # ECR inference container
│   │   └── requirements.txt
│   ├── dashboard/
│   │   ├── streamlit_app.py         # Cloud-aware dashboard (App Runner)
│   │   ├── Dockerfile               # ECR dashboard container
│   │   └── requirements.txt
│   ├── infra/
│   │   ├── s3_setup.py              # Create S3 buckets + policies
│   │   ├── dynamodb_setup.py        # Create DynamoDB table + GSIs
│   │   ├── ecr_setup.py             # Create ECR repos, push images
│   │   └── lambda_setup.py          # Deploy Lambda from ECR image
│   └── upload_image.py              # CLI: upload image, poll triage result
├── app/
│   └── streamlit_app.py             # Offline-only local dashboard
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_model_training.ipynb
│   ├── 03_fuzzy_walkthrough.ipynb   # Live FIS membership visualization
│   └── 04_baseline_vs_hybrid.ipynb  # Full metrics comparison
├── tests/
│   └── test_pipeline.py
├── Dockerfile                        # Main project container
├── requirements.txt
└── README.md
```

---

## ⚡ Quick Start

### Prerequisites
```bash
pip install -r requirements.txt
# AWS CLI configured: aws configure
```

### 1. Run locally (fully offline)
```bash
# Single image inference
python pipeline/inference.py --image path/to/image.jpg

# Launch offline dashboard
streamlit run app/streamlit_app.py
```

### 2. Deploy AWS infrastructure
```bash
# Create S3 buckets
python aws/infra/s3_setup.py

# Create DynamoDB table
python aws/infra/dynamodb_setup.py

# Build + push Docker images to ECR
python aws/infra/ecr_setup.py

# Deploy Lambda + App Runner
python aws/infra/lambda_setup.py
```

### 3. Upload an image for cloud inference
```bash
python aws/upload_image.py --image path/to/image.jpg --aircraft-id TAIL-001
```

### 4. Run baseline vs. hybrid comparison
```bash
python pipeline/metrics.py --test-dir data/splits/test/ --output results/
# Or open notebooks/04_baseline_vs_hybrid.ipynb
```

---

## 🧠 Tech Stack

| Layer | Technology | Why |
|---|---|---|
| Vision Backbone | MobileNetV3-Small (PyTorch) | Edge-optimized: < 3ms CPU inference, < 10 MB ONNX |
| Fuzzy Engine | scikit-fuzzy (Mamdani FIS) | Full interpretability, auditable rule base |
| Classical CV | OpenCV (Laplacian variance) | Model-agnostic texture signal for Rule R4 |
| Dashboard | Streamlit | Rapid, fully offline-capable |
| Cloud Storage | Amazon S3 | Scalable image + result storage |
| Serverless Inference | AWS Lambda (container) | Zero-cost idle; scales on demand |
| Persistent Log | Amazon DynamoDB | Fleet-scale queryable triage history |
| Dashboard Hosting | AWS App Runner | Auto-scaling container deployment |
| Container Registry | Amazon ECR | Private image registry for Lambda + App Runner |
| Explainability | Grad-CAM | Visual proof of what the CNN attends to |
| Model Export | ONNX / TFLite | Enables ARM/Jetson edge deployment |

---

## 🛣️ Roadmap

- [ ] Multi-input FIS: add surface reflectivity + historical defect location as additional fuzzy inputs
- [ ] On-device active learning: mechanic Yellow-case overrides feed back to refine membership boundaries
- [ ] Federated OTA updates: ground stations share learned defect patterns without centralizing raw imagery
- [ ] Auto work-order generation: Red/Yellow triage events populate maintenance scheduling systems
- [ ] Jetson Nano / Raspberry Pi deployment validation

---

## 👥 Team

**Team Hikari** — Tata Technologies InnoVent 2026

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
