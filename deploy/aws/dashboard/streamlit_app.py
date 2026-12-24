"""
aws/dashboard/streamlit_app.py
Cloud-aware Streamlit dashboard for Neuro-Fuzzy Aero-Inspector.
Deployed on AWS App Runner, reads from DynamoDB + S3.

Features:
  - Live triage grid: color-coded GREEN/YELLOW/RED inspection results
  - Click-to-review: loads fuzzy membership plots for any image
  - Grad-CAM overlay display fetched from S3
  - Mechanic confirm/override workflow (writes back to DynamoDB)
  - Metrics panel: triage distribution + comparison vs. baseline
  - Fleet view: query all results for any aircraft tail number
"""

from __future__ import annotations

import io
import json
import os
from datetime import datetime, timedelta, timezone

import boto3
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from botocore.exceptions import ClientError

# --------------------------------------------------------------------------- #
# Config                                                                      #
# --------------------------------------------------------------------------- #
RESULTS_BUCKET = os.environ.get("RESULTS_BUCKET", "neuro-fuzzy-results-demo")
RAW_BUCKET = os.environ.get("RAW_BUCKET", "neuro-fuzzy-raw-demo")
DYNAMODB_TABLE = os.environ.get("DYNAMODB_TABLE", "AeroInspectionResults")
REGION = os.environ.get("AWS_DEFAULT_REGION", "us-east-1")

st.set_page_config(
    page_title="✈️ Neuro-Fuzzy Aero-Inspector",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------- #
# AWS clients (cached)                                                        #
# --------------------------------------------------------------------------- #
@st.cache_resource
def get_aws_clients():
    session = boto3.Session(region_name=REGION)
    return {
        "s3": session.client("s3"),
        "dynamodb": session.resource("dynamodb"),
    }


@st.cache_data(ttl=30)
def fetch_recent_results(aircraft_id: str = None, label_filter: str = None,
                          hours: int = 24, limit: int = 50) -> list[dict]:
    """Query DynamoDB for recent triage results."""
    clients = get_aws_clients()
    table = clients["dynamodb"].Table(DYNAMODB_TABLE)
    cutoff = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()

    try:
        if aircraft_id:
            response = table.query(
                IndexName="TriageByAircraft",
                KeyConditionExpression="aircraft_id = :aid AND #ts >= :cutoff",
                ExpressionAttributeNames={"#ts": "timestamp"},
                ExpressionAttributeValues={":aid": aircraft_id, ":cutoff": cutoff},
                ScanIndexForward=False,
                Limit=limit,
            )
        elif label_filter:
            response = table.query(
                IndexName="TriageByLabel",
                KeyConditionExpression="triage_label = :label AND #ts >= :cutoff",
                ExpressionAttributeNames={"#ts": "timestamp"},
                ExpressionAttributeValues={":label": label_filter, ":cutoff": cutoff},
                ScanIndexForward=False,
                Limit=limit,
            )
        else:
            response = table.scan(
                FilterExpression="#ts >= :cutoff",
                ExpressionAttributeNames={"#ts": "timestamp"},
                ExpressionAttributeValues={":cutoff": cutoff},
                Limit=limit,
            )
        return response.get("Items", [])
    except ClientError as e:
        st.error(f"DynamoDB error: {e}")
        return []


@st.cache_data(ttl=300)
def fetch_image_from_s3(s3_key: str) -> bytes | None:
    """Download an image from S3 results bucket."""
    clients = get_aws_clients()
    try:
        obj = clients["s3"].get_object(Bucket=RESULTS_BUCKET, Key=s3_key)
        return obj["Body"].read()
    except ClientError:
        return None


def update_review_status(image_id: str, aircraft_id: str, status: str, notes: str = ""):
    """Write mechanic review decision back to DynamoDB."""
    clients = get_aws_clients()
    table = clients["dynamodb"].Table(DYNAMODB_TABLE)
    table.update_item(
        Key={"image_id": image_id, "aircraft_id": aircraft_id},
        UpdateExpression="SET human_review_status = :s, mechanic_notes = :n",
        ExpressionAttributeValues={":s": status, ":n": notes},
    )


# --------------------------------------------------------------------------- #
# Fuzzy membership plot                                                       #
# --------------------------------------------------------------------------- #

def render_membership_plot(cnn_confidence: float, texture_variance: float,
                            severity_score: float, triage_label: str) -> plt.Figure:
    """Generate the live fuzzy membership visualization — the primary 'wow' factor."""
    from fuzzy.fis_config import get_membership_values

    mv = get_membership_values(cnn_confidence, texture_variance)
    conf_uni = np.array(mv["universe"]["confidence"])
    tex_uni = np.array(mv["universe"]["texture"])

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.suptitle(
        f"Fuzzy Inference: confidence={cnn_confidence:.3f}, texture={texture_variance:.3f} → "
        f"severity={severity_score:.1f} [{triage_label}]",
        fontsize=12, fontweight="bold"
    )

    # --- CNN Confidence MFs ---
    ax = axes[0]
    ax.plot(conf_uni, mv["universe"]["conf_low"], "b-", label="Low", lw=2)
    ax.plot(conf_uni, mv["universe"]["conf_med"], "g-", label="Medium", lw=2)
    ax.plot(conf_uni, mv["universe"]["conf_high"], "r-", label="High", lw=2)
    ax.axvline(cnn_confidence, color="k", ls="--", lw=1.5, label=f"Input={cnn_confidence:.3f}")
    ax.fill_between(conf_uni, mv["universe"]["conf_low"], alpha=0.1, color="b")
    ax.fill_between(conf_uni, mv["universe"]["conf_med"], alpha=0.1, color="g")
    ax.fill_between(conf_uni, mv["universe"]["conf_high"], alpha=0.1, color="r")
    ax.set(title="CNN Confidence", xlabel="Confidence", ylabel="Membership Degree", ylim=(-0.05, 1.1))
    ax.legend(fontsize=8)

    # --- Texture Variance MFs ---
    ax = axes[1]
    ax.plot(tex_uni, mv["universe"]["tex_low"], "b-", label="Low (smooth surface)", lw=2)
    ax.plot(tex_uni, mv["universe"]["tex_high"], "r-", label="High (crack-like)", lw=2)
    ax.axvline(texture_variance, color="k", ls="--", lw=1.5, label=f"Input={texture_variance:.3f}")
    ax.fill_between(tex_uni, mv["universe"]["tex_low"], alpha=0.1, color="b")
    ax.fill_between(tex_uni, mv["universe"]["tex_high"], alpha=0.1, color="r")
    ax.set(title="Texture Variance (Laplacian)", xlabel="Variance", ylim=(-0.05, 1.1))
    ax.legend(fontsize=8)

    # --- Triage result indicator ---
    ax = axes[2]
    severity_uni = np.linspace(0, 100, 300)
    benign_mf = np.maximum(0, np.minimum(1, (35 - severity_uni) / (35 - 0)))
    ambiguous_mf = np.maximum(0, 1 - np.abs(severity_uni - 50) / 25)
    critical_mf = np.maximum(0, np.minimum(1, (severity_uni - 65) / (100 - 65)))

    ax.plot(severity_uni, benign_mf, "g-", label="Benign", lw=2)
    ax.plot(severity_uni, ambiguous_mf, "y-", label="Ambiguous", lw=2, color="orange")
    ax.plot(severity_uni, critical_mf, "r-", label="Critical", lw=2)
    ax.axvline(severity_score, color="k", ls="--", lw=2, label=f"Score={severity_score:.1f}")

    color_map = {"GREEN": "green", "YELLOW": "orange", "RED": "red"}
    ax.fill_between([0, 30], 0, 1, alpha=0.08, color="green")
    ax.fill_between([30, 70], 0, 1, alpha=0.08, color="orange")
    ax.fill_between([70, 100], 0, 1, alpha=0.08, color="red")
    ax.set(title=f"Severity Output → {triage_label}", xlabel="Severity Score (0–100)", ylim=(-0.05, 1.1))
    ax.legend(fontsize=8)

    plt.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Triage color styling                                                        #
# --------------------------------------------------------------------------- #

def label_badge(label: str) -> str:
    styles = {
        "GREEN": "background:#1B5E20;color:white;padding:3px 10px;border-radius:4px;font-weight:bold",
        "YELLOW": "background:#E65100;color:white;padding:3px 10px;border-radius:4px;font-weight:bold",
        "RED": "background:#B71C1C;color:white;padding:3px 10px;border-radius:4px;font-weight:bold",
    }
    emoji = {"GREEN": "🟢", "YELLOW": "🟡", "RED": "🔴"}
    style = styles.get(label, "")
    icon = emoji.get(label, "")
    return f'<span style="{style}">{icon} {label}</span>'


# --------------------------------------------------------------------------- #
# Sidebar                                                                     #
# --------------------------------------------------------------------------- #

def render_sidebar() -> dict:
    st.sidebar.image(
        "https://upload.wikimedia.org/wikipedia/commons/thumb/4/47/PNG_transparency_demonstration_1.png/280px-PNG_transparency_demonstration_1.png",
        width=60,
    )
    st.sidebar.title("✈️ Aero-Inspector")
    st.sidebar.markdown("**Team Hikari · Tata Innovent 2026**")
    st.sidebar.divider()

    filters = {}
    filters["view"] = st.sidebar.radio(
        "View", ["🏠 Dashboard", "🔍 Fleet Search", "📊 Metrics", "📤 Upload"]
    )
    filters["hours"] = st.sidebar.slider("Time window (hours)", 1, 168, 24)
    filters["label_filter"] = st.sidebar.selectbox(
        "Filter by triage", ["All", "RED", "YELLOW", "GREEN"], index=0
    )
    filters["aircraft_id"] = st.sidebar.text_input("Aircraft ID (optional)", "")
    return filters


# --------------------------------------------------------------------------- #
# Dashboard view                                                              #
# --------------------------------------------------------------------------- #

def render_dashboard(filters: dict):
    st.title("✈️ Neuro-Fuzzy Aero-Inspector — Live Dashboard")
    st.markdown("*Hybrid CNN + Fuzzy Logic aircraft surface defect triage*")

    label_filter = None if filters["label_filter"] == "All" else filters["label_filter"]
    aircraft_id = filters["aircraft_id"] or None

    with st.spinner("Loading triage results..."):
        results = fetch_recent_results(
            aircraft_id=aircraft_id,
            label_filter=label_filter,
            hours=filters["hours"],
        )

    if not results:
        st.info("No results found for the selected filters.")
        return

    # Summary stats
    total = len(results)
    green = sum(1 for r in results if r.get("triage_label") == "GREEN")
    yellow = sum(1 for r in results if r.get("triage_label") == "YELLOW")
    red = sum(1 for r in results if r.get("triage_label") == "RED")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Inspected", total)
    col2.metric("🟢 Auto-Cleared", green, f"{green/total*100:.0f}%")
    col3.metric("🟡 Human Review", yellow, f"{yellow/total*100:.0f}%")
    col4.metric("🔴 Escalated", red, f"{red/total*100:.0f}%")

    st.divider()

    # Triage grid
    st.subheader("Triage Grid (click to review)")
    cols = st.columns(4)
    for idx, item in enumerate(results):
        with cols[idx % 4]:
            label = item.get("triage_label", "UNKNOWN")
            badge = label_badge(label)

            annotated_key = item.get("result_s3_key", "")
            img_bytes = fetch_image_from_s3(annotated_key) if annotated_key else None

            if img_bytes:
                img_arr = np.frombuffer(img_bytes, dtype=np.uint8)
                img_bgr = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                st.image(img_rgb, use_container_width=True)
            else:
                # Placeholder when image not available
                placeholder = np.ones((120, 160, 3), dtype=np.uint8) * 60
                st.image(placeholder, use_container_width=True)

            st.markdown(badge, unsafe_allow_html=True)
            st.caption(
                f"Aircraft: {item.get('aircraft_id', '?')} | "
                f"Score: {item.get('severity_score', '?')}"
            )

            if label in ("YELLOW", "RED"):
                if st.button(f"Review", key=f"review_{idx}"):
                    st.session_state["selected_item"] = item

    # Detail review panel
    if "selected_item" in st.session_state:
        render_review_panel(st.session_state["selected_item"])


# --------------------------------------------------------------------------- #
# Detail / Review panel                                                      #
# --------------------------------------------------------------------------- #

def render_review_panel(item: dict):
    st.divider()
    st.subheader(f"🔍 Reviewing: {item.get('image_id', 'Unknown')[:12]}...")

    label = item.get("triage_label", "UNKNOWN")
    conf = float(item.get("cnn_confidence", 0))
    tex = float(item.get("texture_variance", 0))
    score = float(item.get("severity_score", 0))

    col1, col2 = st.columns([2, 3])

    with col1:
        st.markdown(f"**Aircraft:** {item.get('aircraft_id', '?')}")
        st.markdown(f"**Time:** {item.get('timestamp', '?')}")
        st.markdown(f"**Triage:** {label_badge(label)}", unsafe_allow_html=True)
        st.markdown(f"**Severity Score:** `{score:.1f}` / 100")
        st.markdown(f"**CNN Confidence:** `{conf:.3f}`")
        st.markdown(f"**Texture Variance:** `{tex:.3f}`")
        st.markdown(f"**Review Status:** `{item.get('human_review_status', '?')}`")

        # Grad-CAM overlay
        annotated_key = item.get("result_s3_key", "")
        if annotated_key:
            img_bytes = fetch_image_from_s3(annotated_key)
            if img_bytes:
                img_arr = np.frombuffer(img_bytes, dtype=np.uint8)
                img_bgr = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
                st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
                         caption="Grad-CAM Overlay", use_container_width=True)

    with col2:
        st.markdown("**Fuzzy Membership Plot:**")
        fig = render_membership_plot(conf, tex, score, label)
        st.pyplot(fig)
        plt.close(fig)

        # Mechanic review actions
        st.markdown("**Mechanic Review:**")
        notes = st.text_area("Notes / Observations", key="mechanic_notes_input")
        action_col1, action_col2 = st.columns(2)
        with action_col1:
            if st.button("✅ Confirm Triage", type="primary"):
                update_review_status(
                    item["image_id"], item["aircraft_id"], "CONFIRMED", notes
                )
                st.success("Triage confirmed and logged.")
                del st.session_state["selected_item"]
                st.rerun()
        with action_col2:
            if st.button("↩️ Override (Downgrade)", type="secondary"):
                update_review_status(
                    item["image_id"], item["aircraft_id"], "OVERRIDDEN", notes
                )
                st.warning("Override recorded — result downgraded.")
                del st.session_state["selected_item"]
                st.rerun()


# --------------------------------------------------------------------------- #
# Metrics panel                                                               #
# --------------------------------------------------------------------------- #

def render_metrics_panel():
    st.title("📊 Pipeline Metrics — Baseline vs. Hybrid")
    st.info("Run `python pipeline/metrics.py` to generate fresh metrics, then upload `results/metrics_report.json` to S3.")

    uploaded = st.file_uploader("Upload metrics_report.json", type="json")
    if uploaded:
        report = json.load(uploaded)
        baseline = report["baseline"]
        hybrid = report["hybrid"]
        triage = report["triage"]
        edge = report.get("edge", {})

        st.subheader("Model Quality Comparison")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Baseline (Binary CNN)**")
            st.metric("Accuracy", f"{baseline['accuracy']:.3f}")
            st.metric("Precision (Defect)", f"{baseline['precision_defect']:.3f}")
            st.metric("Recall (Defect)", f"{baseline['recall_defect']:.3f}")
            st.metric("F1-Score (Defect)", f"{baseline['f1_defect']:.3f}")
            st.metric("False Negative Rate ↓", f"{baseline['false_negative_rate']:.3f}")
            st.metric("False Positive Rate ↓", f"{baseline['false_positive_rate']:.3f}")
        with col2:
            st.markdown("**Hybrid (CNN + Fuzzy FIS)**")
            st.metric("Accuracy", f"{hybrid['accuracy']:.3f}",
                      delta=f"{hybrid['accuracy'] - baseline['accuracy']:+.3f}")
            st.metric("Precision (Defect)", f"{hybrid['precision_defect']:.3f}",
                      delta=f"{hybrid['precision_defect'] - baseline['precision_defect']:+.3f}")
            st.metric("Recall (Defect)", f"{hybrid['recall_defect']:.3f}",
                      delta=f"{hybrid['recall_defect'] - baseline['recall_defect']:+.3f}")
            st.metric("F1-Score (Defect)", f"{hybrid['f1_defect']:.3f}",
                      delta=f"{hybrid['f1_defect'] - baseline['f1_defect']:+.3f}")
            st.metric("False Negative Rate ↓", f"{hybrid['false_negative_rate']:.3f}",
                      delta=f"{hybrid['false_negative_rate'] - baseline['false_negative_rate']:+.3f}")
            st.metric("False Positive Rate ↓", f"{hybrid['false_positive_rate']:.3f}",
                      delta=f"{hybrid['false_positive_rate'] - baseline['false_positive_rate']:+.3f}")

        st.divider()
        st.subheader("Triage Distribution")
        col1, col2, col3 = st.columns(3)
        col1.metric("🟢 Auto-Cleared", f"{triage['auto_clear_pct']}%")
        col2.metric("🟡 Human Review", f"{triage['human_review_pct']}%")
        col3.metric("🔴 Escalated", f"{triage['escalation_pct']}%")

        st.metric("Escalation Catch Rate", f"{triage['escalation_catch_rate']:.1%}")

        if edge:
            st.divider()
            st.subheader("Edge / Deployment")
            col1, col2, col3 = st.columns(3)
            col1.metric("Model Size", f"{edge.get('model_size_mb', '?')} MB")
            col2.metric("Inference Latency", f"{edge.get('full_pipeline_avg_ms', '?')} ms/img")
            col3.metric("Throughput", f"{edge.get('throughput_images_per_min', '?'):.0f} img/min")


# --------------------------------------------------------------------------- #
# Upload panel                                                               #
# --------------------------------------------------------------------------- #

def render_upload_panel():
    st.title("📤 Upload Image for Inspection")
    st.markdown("Upload an aircraft surface image to trigger the full CNN + FIS triage pipeline.")

    aircraft_id = st.text_input("Aircraft ID / Tail Number", "TAIL-001")
    uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

    if uploaded_file and aircraft_id:
        if st.button("🚀 Run Inspection", type="primary"):
            clients = get_aws_clients()
            from datetime import datetime, timezone
            import uuid

            ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            img_uuid = str(uuid.uuid4())[:8]
            s3_key = f"uploads/{aircraft_id}/{ts}/{img_uuid}_{uploaded_file.name}"

            with st.spinner("Uploading to S3 and triggering inference..."):
                try:
                    clients["s3"].upload_fileobj(
                        uploaded_file,
                        RAW_BUCKET,
                        s3_key,
                        ExtraArgs={"ContentType": "image/jpeg"},
                    )
                    st.success(f"✅ Uploaded: `s3://{RAW_BUCKET}/{s3_key}`")
                    st.info(
                        "Lambda is now processing the image. "
                        "Refresh the Dashboard in ~10–30 seconds to see the result."
                    )
                except ClientError as e:
                    st.error(f"Upload failed: {e}")


# --------------------------------------------------------------------------- #
# Main                                                                       #
# --------------------------------------------------------------------------- #

def main():
    filters = render_sidebar()

    view = filters["view"]
    if "Dashboard" in view:
        render_dashboard(filters)
    elif "Fleet" in view:
        st.title("🔍 Fleet Search")
        aircraft_id = st.text_input("Enter Aircraft Tail Number")
        if aircraft_id:
            results = fetch_recent_results(aircraft_id=aircraft_id, hours=filters["hours"])
            st.write(f"Found {len(results)} results for **{aircraft_id}**")
            st.dataframe(
                [
                    {
                        "Time": r.get("timestamp", "?")[:19],
                        "Triage": r.get("triage_label", "?"),
                        "Score": r.get("severity_score", "?"),
                        "CNN Conf": r.get("cnn_confidence", "?"),
                        "Texture": r.get("texture_variance", "?"),
                        "Review": r.get("human_review_status", "?"),
                    }
                    for r in results
                ],
                use_container_width=True,
            )
    elif "Metrics" in view:
        render_metrics_panel()
    elif "Upload" in view:
        render_upload_panel()


if __name__ == "__main__":
    main()

