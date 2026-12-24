# Neuro-Fuzzy Aero-Inspector — Tech Stack
**Team Hikari | Edge AI for Aerospace Defect Inspection | 100% Offline Capable**

---

## 1. Data & Preprocessing
- **Dataset:** Start with a public aerospace/metal-surface defect dataset (e.g., NEU Surface Defect, Severstal Steel Defect, or MVTec AD as a stand-in for texture anomalies) since real aircraft-skin crack datasets are scarce.
- **Augmentation:** Synthetic scratches and hairline cracks generated with OpenCV / Albumentations.
- **Labeling:** Roboflow or CVAT for bounding boxes / segmentation masks if localization is needed, not just classification.
- **Preprocessing:** OpenCV for contrast normalization and patch extraction from high-resolution images (aerospace panels are large — tiling helps).

## 2. Vision Model
- **Architecture:** MobileNetV3-Small/Large (torchvision has pretrained weights) — strong accuracy/latency tradeoff for edge deployment.
- **Framework:** PyTorch — flexible for extracting raw logits before softmax, which the fuzzy stage needs.
- **Training:** Transfer learning — freeze backbone, fine-tune the classifier head on the defect dataset. Use Google Colab (free T4 GPU) for training; export to ONNX or TorchScript for the edge deployment story.
- **Key output:** Don't just take argmax — pull raw logits / softmax probabilities per class (e.g., benign / micro-crack / critical). These feed the fuzzy system instead of a hard label.

## 3. Fuzzy Inference System (Core Differentiator)
- **Library:** `scikit-fuzzy` (skfuzzy) — implements a Mamdani-type FIS in Python.
- **Design structure:**
  - **Inputs:** softmax confidence score(s) from the CNN (e.g., "defect probability", "class entropy/uncertainty").
  - **Membership functions:** triangular / trapezoidal fuzzy sets — *Likely Benign*, *Ambiguous*, *Likely Critical* — over the confidence range.
  - **Rule base:** ~5–10 hand-written rules, e.g. "IF confidence IS low AND entropy IS high THEN flag = ambiguous."
  - **Output:** defuzzified score (centroid method) mapped to Green / Yellow / Red triage bands.
- **Key pitch insight for judges:** this is the part judges will probe hardest — have a notebook ready that visualizes the membership functions and walks through a concrete example: fuzzification → rule firing → defuzzification.

## 4. Orchestration Pipeline
A single module (`inference_pipeline.py`) that executes end-to-end:

`Load Image → CNN Forward Pass → Extract Logits → Feed into skfuzzy FIS → Output Triage Label + Confidence Band`

Keep this decoupled so the vision model can be swapped or upgraded later.

## 5. Dashboard / UI
**Streamlit** — matches the pitch deck, fast to build:
- Image upload or folder batch mode
- Color-coded triage overlay (Green / Yellow / Red) on the image
- Live fuzzy membership plot (matplotlib) per inspected image
- Summary table (90% auto-cleared vs. 10% flagged) — the key demo metric

Runs entirely local via `streamlit run app.py`, no external API calls — supports the "100% offline" claim.

## 6. "Edge / Offline" Story for the Demo
Real physical edge hardware is unlikely to be available at the hackathon — that's fine. Demonstrate offline capability by running the entire pipeline on a laptop with Wi-Fi off, and quantize/export the model (ONNX + `onnxruntime`, or TFLite if using TensorFlow) to show it could run on ARM / edge boards like a Jetson Nano or Raspberry Pi.

## 7. Suggested Repository Structure
```
neuro-fuzzy-aero-inspector/
├── data/                    # sample images, dataset splits
├── models/
│   ├── train_mobilenetv3.py
│   └── export_onnx.py
├── fuzzy/
│   └── fis_config.py        # membership functions + rules
├── pipeline/
│   └── inference.py         # CNN -> FIS -> triage
├── app/
│   └── streamlit_app.py
└── notebooks/
    └── demo_fuzzy_walkthrough.ipynb
```

## 8. Priority Order for Hackathon Timeline
1. **MobileNetV3 classifier:** get a baseline classifier working on any dataset (even a quick Kaggle one) — don't over-engineer accuracy early on.
2. **Fuzzy inference system:** build the scikit-fuzzy FIS on dummy/real logits and get the membership visualization working — this is the primary "wow" factor.
3. **Dashboard integration:** wire both the vision model and FIS into the Streamlit dashboard.
4. **Metric polish:** polish the triage summary stats (90% auto-clear / 10% human review split), since that's the headline value metric in the pitch deck.

---
*Prepared for Team Hikari — Neuro-Fuzzy Aero-Inspector (Tata Technologies hackathon track: Edge AI for Intelligent Inspection & Defect Detection)*
