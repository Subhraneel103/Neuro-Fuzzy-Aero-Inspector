# Neuro-Fuzzy Aero-Inspector — Full System Design

**Team:** Hikari
**Industry Vertical:** Aerospace
**Project Category:** Edge AI for Intelligent Inspection & Defect Detection

---

## 1. System Overview

Neuro-Fuzzy Aero-Inspector is an **edge-based hybrid intelligence pipeline** that combines a lightweight Convolutional Neural Network (CNN) with a Mamdani-type Fuzzy Inference System (FIS) to move aircraft surface inspection away from rigid binary "Pass/Fail" classification and toward **nuanced, human-mechanic-like defect triage**.

The system ingests high-resolution aerospace surface imagery (from drones or fixed sensors), extracts defect-relevant features via a CNN, and instead of thresholding those features into a hard decision, routes the raw neural logits into a fuzzy logic controller that quantifies **ambiguity** — producing a graded output (Clear / Ambiguous / Critical) rather than a false-confident binary verdict. The entire pipeline runs **fully offline** on local ground-station hardware, with no cloud dependency.

### Core Design Goals
| Goal | How the design achieves it |
|---|---|
| Eliminate binary overconfidence | Neural logits → Fuzzy Inference System instead of a hard threshold/softmax cutoff |
| Reduce false negatives/positives on ambiguous textures | Membership functions model "Likely Benign / Ambiguous / Likely Critical" as continuous degrees |
| Cut human review load | Autonomous triage auto-clears ~90% of clearly benign cases at the edge |
| Work with zero connectivity | Entire pipeline (CNN inference + FIS + dashboard) runs locally, no cloud round-trip |
| Be cheap & scalable | Runs on commodity x86/ARM ground-station hardware; OTA software updates, no new hardware needed |

---

## 2. High-Level Architecture

```mermaid
flowchart TD
    A[Input Layer<br/>Drone / Fixed Sensor] -->|High-res images + sensor telemetry| B[Stage 1: Edge Compute<br/>Local Ground-Station / Google Colab]
    B --> C[Stage 2: Feature Extraction<br/>MobileNetV3 CNN Backbone]
    C -->|Raw logits / confidence scores| D[Stage 3: Hybrid Logic Layer<br/>Mamdani Fuzzy Inference System - scikit-fuzzy]
    D -->|Green: Clear| E1[Auto-Cleared<br/>~90% of cases]
    D -->|Yellow: Ambiguous| E2[Flagged for Human Expert Review]
    D -->|Red: Critical| E3[Immediate Escalation / Grounding Alert]
    E1 --> F[Stage 4: Output & Visualization<br/>Streamlit Dashboard - Digital Twin]
    E2 --> F
    E3 --> F
    F --> G[Offline Local Storage / Report Log]
```

### Pipeline Stages (as defined in the project's Technologies/Framework slide)

1. **Input: Aerospace Telemetry** — Drone or fixed sensor captures high-resolution images and raw sensor data of aircraft surfaces.
2. **Stage 1 — Edge Compute** — Runs on Google Colab (dev/training) or local ground-station hardware (production), using lightweight MobileNetV3 architectures suited for edge deployment.
3. **Stage 2 — Feature Extraction** — A CNN (PyTorch/TensorFlow) processes the raw image data into feature embeddings / logits.
4. **Stage 3 — Hybrid Logic** — Logits are **not thresholded directly**. They are passed into a custom Mamdani-type Fuzzy Inference System (scikit-fuzzy) which quantifies ambiguity instead of forcing a binary decision. Ambiguous cases route to human expert review.
5. **Output: Defect Triage & Visualization** — Results are rendered on a Streamlit dashboard as a color-coded overlay: **Green = Clear, Yellow = Ambiguous, Red = Critical**, all operating fully offline.

---

## 3. Component-Level Design

### 3.1 Data Acquisition Layer
- **Sources:** Drone-mounted cameras, fixed ground-station sensors/cameras.
- **Output:** High-resolution RGB images + associated sensor metadata (timestamp, location on airframe, lighting/exposure info).
- **Responsibility:** Capture and stage raw inspection data for the edge compute stage; no processing intelligence here.

### 3.2 Edge Compute Layer
- **Hardware:** Portable local ground-station server rack (x86/ARM), or Google Colab during development/training.
- **Responsibility:** Hosts the model runtime (PyTorch/TensorFlow) and orchestrates the pipeline. No external network calls — this is the "air-gapped" boundary of the system.

### 3.3 Feature Extraction — CNN (MobileNetV3)
- **Model:** MobileNetV3 — chosen for its low parameter count / latency, suited to edge inference without GPU-heavy infrastructure.
- **Input:** Preprocessed image tiles/patches from the surface scan.
- **Output:** Raw logits / class-confidence scores per region (NOT a final pass/fail label — this is deliberately left "unresolved" for the fuzzy layer).
- **Why not stop here:** Standard CNNs with a softmax/threshold cutoff are the "overconfidence trap" the problem statement calls out — they produce mathematically overconfident binary outputs even on ambiguous textures (e.g., paint scratch vs. micro-crack).

### 3.4 Hybrid Logic Layer — Fuzzy Inference System (the core innovation)
- **Type:** Mamdani-type Fuzzy Inference System, implemented in `scikit-fuzzy`.
- **Input variable:** Neural network logit / confidence score (continuous, 0–1 or normalized range).
- **Membership functions (fuzzy sets on the logit axis):**
  - `Likely Benign`
  - `Ambiguous`
  - `Likely Critical`
- **Fuzzification → Rule Evaluation → Defuzzification:**
  1. Fuzzify the incoming CNN logit against the three membership functions.
  2. Apply Mamdani-style IF-THEN rules (e.g., *IF logit is Likely Benign AND texture-variance is Low THEN output is Clear*).
  3. Aggregate rule outputs and defuzzify (e.g., centroid method) into a final triage score.
- **Output classes:**
  | Output | Meaning | Downstream Action |
  |---|---|---|
  | 🟢 Green (Clear) | High confidence, benign | Auto-cleared, logged, no human action |
  | 🟡 Yellow (Ambiguous) | Low confidence / borderline | Flagged and queued for human mechanic review |
  | 🔴 Red (Critical) | High confidence, safety-critical | Immediate escalation / grounding alert |
- **Design intent:** This layer is what lets the system behave like an "experienced aircraft mechanic" — reasoning in degrees of certainty instead of a hard cutoff.

### 3.5 Autonomous Triage Controller
- **Function:** Sits logically between the FIS output and the dashboard/human loop.
- **Behavior:** Automatically clears ~90% of obviously benign findings at the edge; routes the remaining ~10% (ambiguous/borderline) to a **human-review queue**, prioritized by severity/confidence.
- **Effect:** Converts inspection from a reactive "blind alert" model into a **proactive triage** workflow — borderline anomalies can be flagged hours before a grounding decision would otherwise be forced.

### 3.6 Presentation Layer — Streamlit Dashboard (Digital Twin)
- **Framework:** Streamlit-based desktop dashboard.
- **Function:** Acts as a high-fidelity digital twin of the aircraft/surface being inspected.
- **Inputs:** High-resolution aerospace telemetry + FIS triage results.
- **Outputs:** Real-time defect triage overlays on the airframe visualization, color-coded (Green/Yellow/Red), entirely offline.
- **Human-in-the-loop:** Mechanics interact with this dashboard to review Yellow-flagged (ambiguous) cases and confirm/override triage.

### 3.7 Storage & Logging
- **Local, offline data store** for: raw images, extracted features, FIS triage decisions, and human review outcomes.
- Supports **OTA (over-the-air) algorithm updates** without hardware changes, so the model/FIS ruleset can evolve as new airframe materials or defect profiles are encountered.

---

## 4. Data Flow (Sequence View)

```mermaid
sequenceDiagram
    participant S as Sensor/Drone
    participant EC as Edge Compute (Local)
    participant CNN as MobileNetV3 CNN
    participant FIS as Fuzzy Inference System
    participant TRI as Autonomous Triage
    participant UI as Streamlit Dashboard
    participant H as Human Mechanic

    S->>EC: High-res image + telemetry
    EC->>CNN: Preprocessed image patch
    CNN->>FIS: Raw logits / confidence score
    FIS->>FIS: Fuzzify -> Apply rules -> Defuzzify
    FIS->>TRI: Triage score (Green/Yellow/Red)
    alt Green (Clear)
        TRI->>UI: Auto-clear, log result
    else Yellow (Ambiguous)
        TRI->>UI: Flag for review
        UI->>H: Present overlay + evidence
        H->>UI: Confirm / override decision
    else Red (Critical)
        TRI->>UI: Immediate escalation alert
        UI->>H: Notify for urgent inspection
    end
    UI->>EC: Store outcome (offline log)
```

---

## 5. Technology Stack

| Layer | Technology |
|---|---|
| Compute / Environment | Google Colab (training/dev), local ground-station hardware (production) |
| Deep Learning Framework | PyTorch or TensorFlow |
| Vision Backbone | MobileNetV3 (lightweight, edge-optimized) |
| Fuzzy Logic Engine | scikit-fuzzy (custom Mamdani-type FIS) |
| Dashboard / UI | Streamlit (desktop, offline) |
| Deployment Target | x86 or ARM edge/ground-station hardware |
| Connectivity Model | 100% offline / air-gapped inference |
| Update Mechanism | OTA (over-the-air) software-only updates |

---

## 6. Non-Functional Requirements

- **Offline-first:** No dependency on cloud connectivity for inference, storage, or visualization — required for remote airfields, hangars, and temporary military runways.
- **Low latency:** Edge inference avoids the "latency trap" of uploading high-res imagery to a central server and waiting for a response.
- **Hardware-agnostic:** Must run on mass-produced x86/ARM ground-station computers — no custom/proprietary hardware.
- **Cost efficiency:** Targeting 90–95% lower cloud costs vs. traditional cloud-dependent inspection pipelines; hardware cost <1% of overall MRO (Maintenance, Repair, Overhaul) costs.
- **Reliability:** 99%+ operational reliability even with zero internet connectivity.
- **Scalability:** Same software-defined pipeline must scale from a 10-aircraft fleet to a 1,000,000-aircraft fleet without added cloud/server infrastructure.
- **Upgradability:** New defect profiles / airframe materials must be addressable via OTA software updates only — zero hardware changes.

---

## 7. Deployment Architecture

```mermaid
flowchart LR
    subgraph Airfield["Airfield / Hangar (No Internet Required)"]
        D1[Drone / Sensor Capture]
        GS[Portable Local Ground-Station Server Rack]
        DASH[Streamlit Dashboard]
        D1 -- Data Cable / Local Link --> GS
        GS --> DASH
    end
    subgraph Maintenance["Maintenance Team"]
        M[Human Mechanic Review]
    end
    DASH <--> M
    GS -.->|Periodic OTA update, when connectivity available| UPD[Software Update Package]
```

- The **entire inference + triage + visualization loop is contained within the airfield/hangar boundary** — no data leaves the site during normal operation.
- OTA updates are the *only* planned external interaction, and only for refreshing the model/FIS rules, not for operational inference.

---

## 8. Why This Design Solves the Stated Problem

| Problem (from Problem Statement) | Design Response |
|---|---|
| Overconfidence Trap — rigid binary Pass/Fail outputs | FIS replaces hard threshold with graded membership functions (Green/Yellow/Red) |
| Material Ambiguity — scratches misclassified as cracks | Fuzzy sets explicitly model "Ambiguous" as a first-class output state, not an error case |
| High-Stakes Liability — false negatives vs. unnecessary groundings | Autonomous triage routes only genuinely uncertain cases to humans, reducing both missed defects and unnecessary groundings |
| Cloud dependency / latency / blind spots | Fully offline, edge-resident pipeline (no server round-trip) |
| Cost & scaling burden | Software-only, commodity-hardware deployment with OTA updates |

---

## 9. Future Extensions (Optional Roadmap)

- Expand the FIS ruleset with additional input variables (e.g., texture variance, surface reflectivity, historical defect location data) for richer multi-input fuzzy rules.
- Federated OTA updates across a fleet so ground-stations share learned defect patterns without centralizing raw imagery.
- Integration with maintenance scheduling systems to auto-populate work orders from Red/Yellow triage events.
- On-device active learning loop where human mechanic overrides on Yellow cases feed back into refining membership function boundaries.
