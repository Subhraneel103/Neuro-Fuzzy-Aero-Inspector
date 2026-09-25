"""
fuzzy/fis_visualizer.py
Standalone FIS visualization utilities — used by notebooks and the Streamlit dashboard.

Generates:
  - Membership function plots (interactive or static)
  - Rule activation heatmaps across (confidence × texture) grid
  - Single-image inference walkthrough plots
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import skfuzzy as fuzz

# Use non-interactive backend for server environments
import os
if os.environ.get("DISPLAY") or os.name == "nt":
    matplotlib.use("TkAgg" if os.name == "nt" else "Agg")
else:
    matplotlib.use("Agg")


def plot_all_membership_functions(save_path: str = None) -> plt.Figure:
    """
    Plot all input and output membership functions in a single figure.
    This is the foundational FIS explainability plot for the demo.
    """
    conf_uni = np.arange(0.0, 1.01, 0.01)
    tex_uni = np.arange(0.0, 1.01, 0.01)
    sev_uni = np.arange(0.0, 101.0, 1.0)

    # Confidence MFs
    conf_low = fuzz.trapmf(conf_uni, [0.0, 0.0, 0.25, 0.50])
    conf_med = fuzz.trimf(conf_uni, [0.30, 0.50, 0.70])
    conf_high = fuzz.trapmf(conf_uni, [0.50, 0.75, 1.0, 1.0])

    # Texture MFs
    tex_low = fuzz.trapmf(tex_uni, [0.0, 0.0, 0.25, 0.50])
    tex_high = fuzz.trapmf(tex_uni, [0.40, 0.65, 1.0, 1.0])

    # Severity MFs
    sev_benign = fuzz.trapmf(sev_uni, [0.0, 0.0, 20.0, 35.0])
    sev_ambig = fuzz.trimf(sev_uni, [25.0, 50.0, 75.0])
    sev_crit = fuzz.trapmf(sev_uni, [65.0, 80.0, 100.0, 100.0])

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Neuro-Fuzzy Aero-Inspector — Membership Functions", fontsize=14, fontweight="bold")

    # --- Input 1: CNN Confidence ---
    ax = axes[0]
    ax.plot(conf_uni, conf_low, "b-", lw=2.5, label="Low")
    ax.plot(conf_uni, conf_med, "g-", lw=2.5, label="Medium")
    ax.plot(conf_uni, conf_high, "r-", lw=2.5, label="High")
    ax.fill_between(conf_uni, conf_low, alpha=0.12, color="b")
    ax.fill_between(conf_uni, conf_med, alpha=0.12, color="g")
    ax.fill_between(conf_uni, conf_high, alpha=0.12, color="r")
    ax.set(title="Input 1: CNN Confidence", xlabel="Confidence Score (0–1)",
           ylabel="Membership Degree", ylim=(-0.05, 1.1))
    ax.legend()
    ax.grid(alpha=0.3)

    # --- Input 2: Texture Variance ---
    ax = axes[1]
    ax.plot(tex_uni, tex_low, "b-", lw=2.5, label="Low (smooth surface)")
    ax.plot(tex_uni, tex_high, "r-", lw=2.5, label="High (crack-like texture)")
    ax.fill_between(tex_uni, tex_low, alpha=0.12, color="b")
    ax.fill_between(tex_uni, tex_high, alpha=0.12, color="r")
    ax.set(title="Input 2: Texture Variance (Laplacian)", xlabel="Variance (normalized 0–1)",
           ylim=(-0.05, 1.1))
    ax.legend()
    ax.grid(alpha=0.3)

    # --- Output: Severity Score ---
    ax = axes[2]
    ax.plot(sev_uni, sev_benign, "g-", lw=2.5, label="Benign")
    ax.plot(sev_uni, sev_ambig, lw=2.5, label="Ambiguous", color="orange")
    ax.plot(sev_uni, sev_crit, "r-", lw=2.5, label="Critical")
    ax.fill_between([0, 30], 0, 1, alpha=0.08, color="green", label="GREEN zone")
    ax.fill_between([30, 70], 0, 1, alpha=0.08, color="orange", label="YELLOW zone")
    ax.fill_between([70, 100], 0, 1, alpha=0.08, color="red", label="RED zone")
    ax.fill_between(sev_uni, sev_benign, alpha=0.12, color="green")
    ax.fill_between(sev_uni, sev_ambig, alpha=0.12, color="orange")
    ax.fill_between(sev_uni, sev_crit, alpha=0.12, color="red")
    ax.set(title="Output: Severity Score (0–100)", xlabel="Severity Score",
           ylim=(-0.05, 1.1))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def plot_severity_heatmap(save_path: str = None) -> plt.Figure:
    """
    2D heatmap of FIS output severity across the confidence × texture grid.
    Visually demonstrates the 5-rule behavior — especially R4 (high conf + low tex → YELLOW).
    """
    from fuzzy.fis_config import build_fis

    fis = build_fis()
    conf_range = np.linspace(0.01, 0.99, 30)
    tex_range = np.linspace(0.01, 0.99, 30)
    severity_grid = np.zeros((len(conf_range), len(tex_range)))

    for i, conf in enumerate(conf_range):
        for j, tex in enumerate(tex_range):
            try:
                fis.input["confidence"] = conf
                fis.input["texture"] = tex
                fis.compute()
                severity_grid[i, j] = fis.output["severity"]
            except Exception:
                severity_grid[i, j] = 50.0  # fallback for edge cases

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("FIS Severity Output Across (Confidence × Texture) Space",
                 fontsize=13, fontweight="bold")

    # Raw severity heatmap
    ax = axes[0]
    im = ax.contourf(tex_range, conf_range, severity_grid, levels=20, cmap="RdYlGn_r")
    plt.colorbar(im, ax=ax, label="Severity Score (0–100)")
    ax.set(xlabel="Texture Variance", ylabel="CNN Confidence",
           title="Defuzzified Severity Score")

    # Add region annotations
    ax.text(0.2, 0.1, "🟢 BENIGN\n(R1)", ha="center", fontsize=10, color="darkgreen", fontweight="bold")
    ax.text(0.8, 0.1, "🟡 AMBIGUOUS\n(R2)", ha="center", fontsize=10, color="darkorange", fontweight="bold")
    ax.text(0.2, 0.85, "🟡 R4:\nAI OVERCONFIDENT\non smooth surface", ha="center", fontsize=8,
            color="darkorange", fontweight="bold")
    ax.text(0.8, 0.85, "🔴 CRITICAL\n(R5)", ha="center", fontsize=10, color="darkred", fontweight="bold")

    # Triage label map
    ax = axes[1]
    label_grid = np.where(severity_grid < 30, 0, np.where(severity_grid < 70, 1, 2))
    cmap = matplotlib.colors.ListedColormap(["#66BB6A", "#FFA726", "#EF5350"])
    bounds = [-0.5, 0.5, 1.5, 2.5]
    norm = matplotlib.colors.BoundaryNorm(bounds, cmap.N)
    ax.contourf(tex_range, conf_range, label_grid, levels=bounds, cmap=cmap, norm=norm)
    ax.set(xlabel="Texture Variance", ylabel="CNN Confidence",
           title="Triage Label Map")

    from matplotlib.patches import Patch
    legend_els = [
        Patch(facecolor="#66BB6A", label="🟢 GREEN (Auto-Clear)"),
        Patch(facecolor="#FFA726", label="🟡 YELLOW (Human Review)"),
        Patch(facecolor="#EF5350", label="🔴 RED (Escalate)"),
    ]
    ax.legend(handles=legend_els, loc="lower right", fontsize=9)

    # Mark R4 region
    ax.annotate("R4: High conf +\nLow texture → YELLOW",
                xy=(0.15, 0.85), xytext=(0.35, 0.7),
                arrowprops=dict(arrowstyle="->", color="black"),
                fontsize=9, color="black", fontweight="bold")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def plot_inference_walkthrough(conf: float, tex: float, save_path: str = None) -> plt.Figure:
    """
    Step-by-step visual walkthrough for a single inference:
    Fuzzification → Rule Activation → Defuzzification
    Perfect for the demo notebook and pitch presentation.
    """
    from fuzzy.fis_config import build_fis, triage_label

    fis = build_fis()
    fis.input["confidence"] = conf
    fis.input["texture"] = tex
    fis.compute()
    severity = float(fis.output["severity"])
    label = triage_label(severity)

    fig = plt.figure(figsize=(16, 5))
    gs = gridspec.GridSpec(1, 4, figure=fig, wspace=0.35)

    # Step 1: Input values
    ax = fig.add_subplot(gs[0])
    ax.text(0.5, 0.8, "INPUTS", ha="center", fontsize=13, fontweight="bold")
    ax.text(0.5, 0.6, f"CNN Confidence\n{conf:.3f}", ha="center", fontsize=11)
    ax.text(0.5, 0.4, f"Texture Variance\n{tex:.3f}", ha="center", fontsize=11)
    ax.text(0.5, 0.1, "Step 1: Receive\nnumeric inputs", ha="center", fontsize=9, style="italic", color="gray")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    # Step 2: Fuzzification
    ax = fig.add_subplot(gs[1])
    conf_uni = np.arange(0.0, 1.01, 0.01)
    conf_low = fuzz.trapmf(conf_uni, [0.0, 0.0, 0.25, 0.50])
    conf_med = fuzz.trimf(conf_uni, [0.30, 0.50, 0.70])
    conf_high = fuzz.trapmf(conf_uni, [0.50, 0.75, 1.0, 1.0])
    ax.plot(conf_uni, conf_low, "b-", lw=1.5, label="Low")
    ax.plot(conf_uni, conf_med, "g-", lw=1.5, label="Med")
    ax.plot(conf_uni, conf_high, "r-", lw=1.5, label="High")
    ax.axvline(conf, color="k", ls="--", lw=2)
    ax.set(title=f"Step 2: Fuzzify\n(confidence={conf:.3f})", xlabel="Confidence", ylim=(-0.05, 1.1))
    ax.legend(fontsize=7); ax.grid(alpha=0.3)

    # Step 3: Rule activation
    ax = fig.add_subplot(gs[2])
    idx = int(round(conf * 100))
    tex_idx = int(round(tex * 100))
    tex_low_mf = fuzz.trapmf(np.arange(0, 1.01, 0.01), [0.0, 0.0, 0.25, 0.50])
    tex_high_mf = fuzz.trapmf(np.arange(0, 1.01, 0.01), [0.40, 0.65, 1.0, 1.0])

    rules = {
        "R1: LowC+LowT → Benign": min(conf_low[idx], tex_low_mf[tex_idx]),
        "R2: LowC+HiT → Ambig": min(conf_low[idx], tex_high_mf[tex_idx]),
        "R3: MedC → Ambig": conf_med[idx],
        "R4: HiC+LowT → Ambig": min(conf_high[idx], tex_low_mf[tex_idx]),
        "R5: HiC+HiT → Crit": min(conf_high[idx], tex_high_mf[tex_idx]),
    }
    ys = list(rules.values())
    labels_r = list(rules.keys())
    colors = ["green", "orange", "orange", "orange", "red"]
    bars = ax.barh(labels_r, ys, color=colors, alpha=0.75)
    ax.set(title="Step 3: Rule Activation\n(firing strength)", xlabel="Activation", xlim=(0, 1.1))
    ax.grid(alpha=0.3)
    for bar, val in zip(bars, ys):
        ax.text(val + 0.02, bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center", fontsize=8)

    # Step 4: Output
    ax = fig.add_subplot(gs[3])
    color_map = {"GREEN": "#66BB6A", "YELLOW": "#FFA726", "RED": "#EF5350"}
    ax.set_facecolor(color_map[label])
    ax.text(0.5, 0.65, label, ha="center", va="center", fontsize=22, fontweight="bold", color="white")
    ax.text(0.5, 0.4, f"Severity: {severity:.1f}/100", ha="center", va="center", fontsize=13, color="white")
    actions = {
        "GREEN": "Auto-Cleared\n✓ No action needed",
        "YELLOW": "Human Review\n⚠ Expert queue",
        "RED": "ESCALATE NOW\n🚨 Ground aircraft",
    }
    ax.text(0.5, 0.15, actions[label], ha="center", va="center", fontsize=10, color="white")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title("Step 4: Defuzzify\n→ Triage Decision", fontweight="bold")

    fig.suptitle(
        f"Fuzzy Inference Walkthrough  |  conf={conf:.3f}, tex={tex:.3f}  →  "
        f"severity={severity:.1f} [{label}]",
        fontsize=12, fontweight="bold"
    )

    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


if __name__ == "__main__":
    # Generate all reference plots
    Path("results/plots").mkdir(parents=True, exist_ok=True)

    print("Generating membership function plot...")
    fig = plot_all_membership_functions("results/plots/membership_functions.png")
    plt.close(fig)

    print("Generating severity heatmap...")
    fig = plot_severity_heatmap("results/plots/severity_heatmap.png")
    plt.close(fig)

    print("Generating inference walkthrough (R4 example: high conf, low texture)...")
    fig = plot_inference_walkthrough(0.85, 0.15, "results/plots/walkthrough_R4.png")
    plt.close(fig)

    print("Generating inference walkthrough (R5 example: high conf, high texture)...")
    fig = plot_inference_walkthrough(0.88, 0.82, "results/plots/walkthrough_R5.png")
    plt.close(fig)

    print("✅ All plots saved to results/plots/")

