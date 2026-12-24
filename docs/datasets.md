# 📦 Datasets for Neuro-Fuzzy Aero-Inspector
### Curated Dataset List, Links & Download Instructions — Team Hikari

> Ranked from most directly relevant (real aircraft surfaces) to most general (industrial proxy materials, good for fast baselines). Use the proxy datasets to get the CNN + fuzzy pipeline working quickly, then bring in the aircraft-specific set for your final demo so judges see real aerospace imagery rather than steel sheets.

---

## 1. Aircraft_Fuselage_DET2023
🔗 https://ieee-dataport.org/documents/aircraftfuselagedet2023-aircraft-fuselage-defect-detection-dataset

| | |
|---|---|
| **Size** | 5,601 images, 4 real aircraft fuselage surface defect types |
| **What it is** | Camera-captured images of real aircraft fuselage surfaces under varying lighting conditions, labeled in COCO, VOC, and YOLO formats, plus an unlabeled image folder |
| **Why it fits** | The only dataset here that is literally aircraft skin, not a proxy material. Use it for your final demo footage so the project visibly matches the "aerospace" pitch, not just steel sheets |
| **How to get it** | Create a free IEEE DataPort account at ieee-dataport.org, open the link above, and download the ZIP directly — no approval wait required |

---

## 2. MVTec AD (Anomaly Detection Dataset)
🔗 https://www.mvtec.com/company/research/datasets/mvtec-ad/downloads

| | |
|---|---|
| **Size** | ~5,000 high-res images across 15 object/texture categories |
| **What it is** | Defect-free training images plus a test set with various real defects, each with pixel-precise ground-truth masks |
| **Why it fits** | Defects range from subtle to obvious — ideal for constructing the Likely-Benign / Ambiguous / Likely-Critical membership functions in your fuzzy inference system |
| **How to get it** | No login required. Download the full dataset (~4.9 GB) or pick individual object categories to keep size manageable. **License: CC BY-NC-SA 4.0** (non-commercial use only) |

---

## 3. NEU Surface Defect Database
🔗 https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database

| | |
|---|---|
| **Size** | 1,800 grayscale images, 6 defect classes |
| **What it is** | Hot-rolled steel sheet images (crazing, inclusion, patches, pitted surface, rolled-in scale, scratches) with bounding-box annotations |
| **Why it fits** | Already referenced in your own Tata Innovent pitch deck as the baseline dataset — keeps your submission consistent with what you pitched |
| **How to get it** | Free Kaggle account required. Click **Download** on the page, or via CLI: `kaggle datasets download -d kaustubhdikshit/neu-surface-defect-database` |

---

## 4. Severstal: Steel Defect Detection
🔗 https://www.kaggle.com/c/severstal-steel-defect-detection/data

| | |
|---|---|
| **Size** | 12,572 images, 4 defect types |
| **What it is** | Defective steel sheet images with pixel-wise segmentation masks, originally a Kaggle competition dataset |
| **Why it fits** | Also named in your pitch deck; larger and more varied than NEU, useful for a more robust CNN baseline |
| **How to get it** | Free Kaggle account required. Open the competition page, click **Join Competition** / accept the rules (required even though it's closed), then download from the Data tab or via `kaggle competitions download -c severstal-steel-defect-detection` |

---

## 5. Surface Crack Detection Dataset
🔗 https://www.kaggle.com/datasets/arunrk7/surface-crack-detection

| | |
|---|---|
| **Size** | 40,000 images (20k crack / 20k no-crack) |
| **What it is** | Concrete surface images split into binary crack / no-crack classes, 227×227 pixels |
| **Why it fits** | Simplest dataset here — good for a first end-to-end pipeline test (CNN → logits → fuzzy stage) before moving to harder multi-class datasets |
| **How to get it** | Free Kaggle account required. Click **Download** on the page, or via CLI: `kaggle datasets download -d arunrk7/surface-crack-detection` |

---

## 6. Deep Neural Network Recognition of Rivet Joint Defects in Aircraft Products *(reference paper)*
🔗 https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9105654/

| | |
|---|---|
| **Size** | Paper only — no public raw dataset download |
| **What it is** | Describes a custom dataset of aircraft rivet joint defects built specifically for a YOLOv5 + MobileNetV3-Large pipeline — the same classifier architecture used in this project |
| **Why it fits** | Not downloadable, but directly relevant methodology: read it for defect class definitions, labeling scheme, and binary vs. multiclass classification structure |
| **How to get it** | Open the link and read directly on the NCBI/PMC site — freely accessible, no login needed |

---

## 🔍 How to Find More Datasets Yourself

- **Kaggle** (kaggle.com/datasets) — search "surface defect", "crack detection", or "anomaly detection" and filter by dataset size. Via CLI: `kaggle datasets list -s "surface defect"`
- **Roboflow Universe** (universe.roboflow.com) — search "aircraft", "aerospace", or "crack". Many datasets are pre-labeled for YOLO/COCO and downloadable in one click, no annotation work needed.
- **IEEE DataPort** (ieee-dataport.org) — search "aircraft defect" or "aerospace inspection". Best source for domain-specific (rather than generic industrial) datasets — this is where the fuselage dataset above came from.
- **Papers with Code** (paperswithcode.com/datasets) — filter by task "Anomaly Detection" or "Defect Detection" to find datasets tied to published benchmarks, useful for citing comparative accuracy numbers in your pitch.

---

## ⚙️ Quick Kaggle CLI Setup (for datasets #3–5)

1. Create a free account at kaggle.com, then go to **Account Settings → Create New API Token** to download `kaggle.json`.
2. Install the CLI: `pip install kaggle`
3. Place the token file at `~/.kaggle/kaggle.json` (or `C:\Users\<user>\.kaggle\kaggle.json` on Windows).
4. Run the dataset-specific download command listed under each entry above.

---

## ✅ Recommended Usage Order

1. Prototype the pipeline end-to-end on **Surface Crack Detection** (simple binary labels, fast to load).
2. Train the real classifier and tune the fuzzy membership functions on **NEU** + **Severstal** + **MVTec AD**.
3. Swap in **Aircraft_Fuselage_DET2023** images for the final demo so the output visibly matches the aerospace pitch.

---

<p align="center"><sub>Prepared for <b>Team Hikari</b> — Neuro-Fuzzy Aero-Inspector · Tata Technologies hackathon track: Edge AI for Intelligent Inspection &amp; Defect Detection</sub></p>
