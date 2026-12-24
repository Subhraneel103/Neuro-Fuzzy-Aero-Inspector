<div align="center">

# ✈️ Neuro-Fuzzy Aero-Inspector

**Hybrid Edge AI Pipeline for Aircraft Surface Defect Triage**

*Team Hikari · Tata Technologies InnoVent 2026*  
*Track: Edge AI for Intelligent Inspection & Defect Detection*

![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-ONNX_Runtime-009688?style=flat-square&logo=fastapi&logoColor=white)
![Node.js](https://img.shields.io/badge/Express-5.x-339933?style=flat-square&logo=node.js&logoColor=white)
![React](https://img.shields.io/badge/React-19_%2B_Vite-61DAFB?style=flat-square&logo=react&logoColor=black)
![Tests](https://img.shields.io/badge/Offline_First-Edge_Ready-blue?style=flat-square)

</div>

---

## Overview

Aircraft surface inspection suffers from the **Overconfidence Trap**: binary AI classifiers force a hard *Pass / Fail* decision even on ambiguous imagery — risking **missed micro-cracks** (safety hazard) or **false grounding alerts** on harmless paint scratches (costing $50K–$200K per AOG incident).

**Neuro-Fuzzy Aero-Inspector** eliminates binary overconfidence by pairing a lightweight **MobileNetV3-Small** vision backbone (ONNX Runtime, **6.09 MB**, **~1.4 ms** CPU inference) with a **5-rule Mamdani Fuzzy Inference System (`scikit-fuzzy`)** and classical **Laplacian texture variance**. Instead of guessing, the system triages every inspection patch into three actionable bands:

| Band | Score | Meaning | Action |
|:---:|:---:|---|---|
| 🟢 **GREEN** | `< 30` | Low defect probability & smooth surface | Auto-cleared (no manual review) |
| 🟡 **YELLOW** | `30–70` | Ambiguous evidence (e.g., paint scratch vs. hairline crack) | Routed to human inspector queue |
| 🔴 **RED** | `> 70` | High defect probability & high surface texture disruption | Immediate escalation / grounding alert |

The entire stack runs **100% offline** on commodity x86/ARM hardware with optional AWS cloud sync (S3, Lambda, DynamoDB, ECR, App Runner).

---

## Quick Start

### Prerequisites
- **Python 3.13+** with dependencies installed in `.venv` (via `uv sync` or `pip install -r requirements.txt`)
- **Node.js 20+** and `npm`

### 1. One-Command Launch (Windows PowerShell)
```powershell
.\start_app.ps1
```
This opens all three services in separate terminal windows:
- **Frontend Dashboard:** http://localhost:5173
- **Express API Gateway:** http://localhost:3001/health
- **FastAPI Engine & Swagger Docs:** http://localhost:8000/docs

### 2. Manual Launch (3 Terminals)
```powershell
# Terminal 1 — FastAPI + ONNX Inference Engine (port 8000)
.\.venv\Scripts\python.exe ml\run_api.py

# Terminal 2 — Express 5 API Gateway (port 3001)
cd backend
npm install   # first time only
npm start

# Terminal 3 — React 19 + Vite Dashboard (port 5173)
cd frontend
npm install   # first time only
npm run dev
```

> **Note:** Copy [`.env.example`](.env.example) to `.env` (or set `ONNX_MODEL_PATH` in your shell) to switch between `mobilenetv3_aircraft.onnx` (default) and `mobilenetv3_aero.onnx`. Copy [`backend/.env.example`](backend/.env.example) to `backend/.env` for gateway settings. With `USE_DYNAMO_LOCAL=true`, the backend uses an in-memory mock store — **no Docker or AWS credentials required**.

### Optional: Legacy Streamlit Dashboard
```powershell
.\.venv\Scripts\streamlit.exe run deploy\streamlit\streamlit_app.py
```

---

## Architecture

```text
React 19 + Vite UI (:5173)
        │  (/api, /uploads proxied)
        ▼
Express 5 API Gateway (:3001) ──────► In-Memory Store / AWS DynamoDB
        │  (multipart image)
        ▼
FastAPI Inference Engine (:8000)
   ├── MobileNetV3-Small (ONNX) ────► cnn_confidence [0–1]
   ├── OpenCV Laplacian Variance ───► texture_variance (scaled per model: 150 aircraft / 800 steel)
   └── Mamdani FIS (scikit-fuzzy) ──► severity_score [0–100] → GREEN / YELLOW / RED
```

### Fuzzy Rule Base (5 Rules)
| Rule | CNN Confidence | Texture Variance | Output Severity | Rationale |
|:---:|:---:|:---:|:---:|---|
| **R1** | Low | Low | Benign | Clean surface |
| **R2** | Low | High | **Ambiguous** | Don't blindly trust low CNN confidence on sharp edges |
| **R3** | Medium | Any | Ambiguous | Uncertain neural prediction |
| **R4** | High | Low | **Ambiguous** | Guard against AI overconfidence on smooth paint scratches |
| **R5** | High | High | Critical | Confirmed structural anomaly |

---

## API Reference

| Service | Method & Endpoint | Description |
|---|---|---|
| FastAPI (`:8000`) | `GET /health` | Service health & active ONNX model check |
| FastAPI (`:8000`) | `GET /rules` | FIS membership functions, rules & thresholds |
| FastAPI (`:8000`) | `POST /inspect` | Single image → CNN + texture + FIS triage + Grad-CAM |
| FastAPI (`:8000`) | `POST /fis/evaluate` | Evaluate FIS directly with numeric inputs |
| FastAPI (`:8000`) | `GET /metrics/summary` | Returns generated benchmark metrics JSON |
| Express (`:3001`) | `GET /health` | Gateway health & bridge mode |
| Express (`:3001`) | `/api/inspect/*` | Single & batch ZIP upload orchestration |
| Express (`:3001`) | `/api/triage/*` | Review queue & human override updates |
| Express (`:3001`) | `/api/metrics/*` | Aggregated triage metrics |

Interactive OpenAPI docs are available at `http://localhost:8000/docs` when FastAPI is running.

---

## Empirical Results

Evaluated using [`ml/pipeline/metrics.py`](ml/pipeline/metrics.py) on two held-out test sets. Full reports and validation cards live in [`results/aircraft/`](results/aircraft/), [`results/neu/`](results/neu/), and [`results/experiments/`](results/experiments/).

### 1. Authentic Aircraft Surface Dataset (`mobilenetv3_aircraft.onnx`, 160 test tiles)
| Metric | Baseline (Binary CNN) | Hybrid (CNN + Mamdani FIS) | Delta |
|---|:---:|:---:|:---:|
| **Defect Recall (Safety)** | 78.75% | **90.00%** | **+11.25%** |
| **False Negative Rate** | 21.25% | **10.00%** | **-11.25%** |
| **Defect F1-Score** | 0.7545 | **0.7619** | +0.0074 |
| **Auto-Cleared (GREEN)** | 0% | **31.9%** (51 tiles) | Labor saved |
| **Human Review (YELLOW)** | 0% | **44.4%** (71 tiles) | Ambiguity buffer |
| **Critical Alert (RED)** | 54.4% | **23.8%** (38 tiles) | Targeted escalation |
| **CPU Latency** | 1.4 ms/img | **3.0 ms/img** | ~20,117 img/min |

| Baseline Confusion Matrix | Hybrid Confusion Matrix | Triage Breakdown |
|:---:|:---:|:---:|
| <img src="results/aircraft/confusion_baseline.png" width="260" alt="Aircraft Baseline Confusion Matrix"/> | <img src="results/aircraft/confusion_hybrid.png" width="260" alt="Aircraft Hybrid Confusion Matrix"/> | <img src="results/aircraft/triage_distribution.png" width="260" alt="Aircraft Triage Distribution"/> |

### 2. NEU Surface Defect Benchmark (`mobilenetv3_aero.onnx`, 98 test tiles)
| Metric | Baseline (Binary CNN) | Hybrid (CNN + Mamdani FIS) | Delta |
|---|:---:|:---:|:---:|
| **Defect Recall (Safety)** | 100.00% | **100.00%** | Zero escapes |
| **False Negative Rate** | 0.00% | **0.00%** | Zero escapes |
| **Auto-Cleared (GREEN)** | 0% | **41.8%** (41 tiles) | Labor saved |
| **Human Review (YELLOW)** | 0% | **42.9%** (42 tiles) | Ambiguity buffer |
| **Critical Alert (RED)** | 56.1% | **15.3%** (15 tiles) | Targeted escalation |
| **CPU Latency** | 1.2 ms/img | **2.7 ms/img** | ~21,975 img/min |

| Baseline Confusion Matrix | Hybrid Confusion Matrix | Triage Breakdown |
|:---:|:---:|:---:|
| <img src="results/neu/confusion_baseline.png" width="260" alt="NEU Baseline Confusion Matrix"/> | <img src="results/neu/confusion_hybrid.png" width="260" alt="NEU Hybrid Confusion Matrix"/> | <img src="results/neu/triage_distribution.png" width="260" alt="NEU Triage Distribution"/> |

> **Why is raw precision slightly lower?** Because the FIS intentionally maps ambiguous `YELLOW` cases to "flagged" during 2×2 binary projection — trading a small number of benign human-review flags for a major jump in defect recall (+11.25% on real aircraft panels).

---

## Testing & CLI Commands

```powershell
# Run automated test suite
.\.venv\Scripts\pytest.exe tests/

# Single-image offline CLI inference
.\.venv\Scripts\python.exe ml\pipeline\inference.py --image path\to\image.jpg

# Re-run benchmark metrics
.\.venv\Scripts\python.exe ml\pipeline\metrics.py --test-dir data\splits\test\ --output results\neu\
```

---

## Project Structure

```text
Neuro-Fuzzy-Aero-Inspector/
├── frontend/               # React 19 + Vite + Tailwind dashboard
├── backend/                # Express 5 API gateway & DynamoDB/mock service
├── ml/                     # Python FastAPI + ML + Fuzzy Inference engine
│   ├── api/                # FastAPI + Uvicorn REST endpoints
│   ├── fuzzy/              # Mamdani FIS configuration & visualizers
│   ├── pipeline/           # ONNX inference, Grad-CAM & evaluation metrics
│   ├── models/             # Training script, ONNX export & checkpoints
│   └── run_api.py          # FastAPI launcher
├── data/                   # Datasets & preparation script
├── results/                # Benchmark reports & charts
│   ├── aircraft/           # Authentic aircraft dataset results
│   ├── neu/                # NEU steel benchmark results
│   └── experiments/        # Experimental comparison outputs
├── deploy/
│   ├── aws/                # Optional Lambda, S3, DynamoDB, ECR & App Runner setup
│   └── streamlit/          # Legacy offline Streamlit dashboard
├── docs/                   # System design, tech stack, datasets & plan
├── tests/                  # Automated pytest suite
├── start_app.ps1           # One-command Windows launcher (all 3 services)
├── pyproject.toml          # Python project config (uv)
├── requirements.txt        # Python dependencies
└── .env.example            # Root environment template
```

---

## Documentation

- [System Design](docs/system-design.md) — Architecture diagrams, safety rationale & compliance overview
- [Tech Stack](docs/tech-stack.md) — Runtime specs, model details & tooling breakdown
- [Datasets](docs/datasets.md) — Dataset sources, citations & download guides
- [Implementation Plan](docs/implementation-plan.md) — Engineering roadmap & design milestones

---

## Optional AWS Cloud Layer

Deployment scripts under [`deploy/aws/`](deploy/aws/) support optional cloud-scale storage and serverless inference (`S3`, `DynamoDB`, `ECR`, `Lambda`, `App Runner`) without placing the cloud on the critical inspection path.

---

<div align="center">
  <sub>Built by <b>Team Hikari</b> for Tata Technologies InnoVent 2026</sub>
</div>
