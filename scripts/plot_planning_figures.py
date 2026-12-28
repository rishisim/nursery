"""Generate the three Milestone 2 planning figures from verified Milestone 1 audit data.

Usage:
    /opt/homebrew/bin/python3.14 scripts/plot_planning_figures.py

Outputs:
    docs/figures/egobabyvlm_baselines.png
    docs/figures/juno_storage_quotas.png
    docs/figures/experimental_roadmap_controls.png

All numerical values trace directly to verified primary sources documented in:
    m1_audit/audit_data.json & m1_audit/audit_report.md
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "docs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "axes.titlesize": 11.5,
    "axes.labelsize": 10,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def plot_egobabyvlm_and_babyzwm() -> None:
    """Figure 1: Passive 1-FPS grounding wall vs. continuous asymmetric world prediction."""
    fig = plt.figure(figsize=(15.8, 7.8))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.14, 1.0], height_ratios=[1.0, 0.44],
                          wspace=0.26, hspace=0.44)

    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b_sub = fig.add_subplot(gs[1, 1])

    # ------------------------------------------------------------------
    # Panel A: Machine-DevBench Overall Accuracy (%) — arXiv:2605.19130v1 Table 3
    # ------------------------------------------------------------------
    panel_a_models = [
        # (label, mean, std, category)
        ("BabyView-LLaVA", 50.5, 3.4, "babyview"),          # arXiv:2605.19130v1 Table 3
        ("BabyView-CLIP+", 53.6, 1.5, "babyview"),          # arXiv:2605.19130v1 Table 3
        ("Ego4D-LLaVA", 49.3, 3.0, "ego4d"),                # arXiv:2605.19130v1 Table 3
        ("Ego4D-CLIP+", 50.8, 3.4, "ego4d"),                # arXiv:2605.19130v1 Table 3
        ("HowTo-CLIP+", 56.1, 2.8, "howto"),                # arXiv:2605.19130v1 Table 3
        ("COCO-MC-shuf100%-CLIP+", 48.8, 4.6, "shuffled"),  # arXiv:2605.19130v1 Table 3
        ("COCO-MC-LLaVA", 61.9, 2.3, "cocomc"),             # arXiv:2605.19130v1 Table 3
        ("COCO-MC-CLIP+", 66.5, 2.4, "cocomc"),             # arXiv:2605.19130v1 Table 3
        ("CLIP-L (web)", 78.8, 0.0, "web"),                 # arXiv:2605.19130v1 Table 3
        ("PE-Core-B (web)", 88.6, 0.0, "web"),              # arXiv:2605.19130v1 Table 3
        ("LLaVA-Mistral-7B (web)", 93.4, 0.0, "web"),       # arXiv:2605.19130v1 Table 3
    ]

    cat_colors = {
        "babyview": "#d95f02",   # Highlight BabyView
        "ego4d": "#e69f6c",      # Uncurated egocentric peer
        "howto": "#7b8cde",      # Instructional video
        "shuffled": "#9aa5b1",   # Destroyed alignment control
        "cocomc": "#2a9d8f",     # Curated image captions
        "web": "#3b528b",        # Web upper bounds
    }

    y_pos = np.arange(len(panel_a_models))
    means = [m[1] for m in panel_a_models]
    stds = [m[2] for m in panel_a_models]
    colors = [cat_colors[m[3]] for m in panel_a_models]
    labels = [m[0] for m in panel_a_models]

    for sep_y in [4.5, 7.5]:
        ax_a.axhline(sep_y, color="#e2e8f0", linestyle="-", linewidth=0.9, zorder=1)

    # Shaded wall band around chance (50.0%)
    ax_a.axvspan(46.5, 56.5, color="#fef3c7", alpha=0.55, zorder=0)
    ax_a.axvline(50.0, color="#b91c1c", linestyle="--", linewidth=1.4, zorder=2)
    ax_a.text(50.5, 10.62, "Chance = 50.0%", color="#b91c1c", fontsize=8.8,
              fontweight="bold", va="bottom", ha="left")

    ax_a.barh(y_pos, means, height=0.66, color=colors, edgecolor="none", zorder=3)
    for yi, m, s in zip(y_pos, means, stds):
        if s > 0:
            ax_a.errorbar(m, yi, xerr=s, fmt="none", ecolor="#1e293b", elinewidth=1.2,
                          capsize=3, zorder=4)
            txt = f"{m:.1f} ± {s:.1f}%"
            x_txt = m + s + 1.0
        else:
            txt = f"{m:.1f}%"
            x_txt = m + 1.0
        weight = "bold" if "BabyView" in labels[yi] else "normal"
        ax_a.text(x_txt, yi, txt, va="center", ha="left", fontsize=8.6,
                  color="#0f172a", fontweight=weight)

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(labels)
    for ticklabel in ax_a.get_yticklabels():
        if "BabyView" in ticklabel.get_text():
            ticklabel.set_fontweight("bold")
            ticklabel.set_color("#9a3412")

    # Generous xlim so right-side callout & legend never touch bar labels (~68 max on bottom rows)
    ax_a.set_xlim(35, 122)
    ax_a.set_ylim(-0.7, 11.25)
    ax_a.set_xlabel("Machine-DevBench Overall Accuracy (%)")
    ax_a.set_title("A. The ~50% Passive 1-FPS Grounding Wall (EgoBabyVLM)", loc="left", pad=10)
    ax_a.grid(axis="x", color="#e2e8f0", linewidth=0.8, zorder=0)
    ax_a.set_axisbelow(True)

    # Diagnostic callout box placed cleanly at x >= ~73 in bottom-right
    diag_text = (
        "Why Passive 1-FPS Collapses (Tables 2 & 4a):\n"
        "• CLIP JSD alignment: BabyView A = 0.012\n"
        "  vs. COCO-MC+ A = 0.916\n"
        "• BabyView unimodal vision collapse:\n"
        "  DINOv2 (No-FT) 45.1% → LLaVA 36.7%"
    )
    ax_a.text(
        0.985, 0.025, diag_text, transform=ax_a.transAxes,
        ha="right", va="bottom", fontsize=8.0, color="#1e293b",
        linespacing=1.32,
        bbox=dict(boxstyle="round,pad=0.45", fc="#f8fafc", ec="#cbd5e1", lw=1.0),
        zorder=5,
    )

    legend_handles_a = [
        mpatches.Patch(color=cat_colors["babyview"], label="BabyView (Infant 1-FPS)"),
        mpatches.Patch(color=cat_colors["ego4d"], label="Ego4D (Adult 1-FPS)"),
        mpatches.Patch(color=cat_colors["howto"], label="HowTo* (Narrated)"),
        mpatches.Patch(color=cat_colors["cocomc"], label="COCO-MC (Curated)"),
        mpatches.Patch(color=cat_colors["shuffled"], label="Shuffled Control"),
        mpatches.Patch(color=cat_colors["web"], label="Web Upper Bounds"),
    ]
    ax_a.legend(handles=legend_handles_a, loc="lower right", bbox_to_anchor=(0.985, 0.255),
                frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=8.0, ncol=1)

    # ------------------------------------------------------------------
    # Panel B (Top): Continuous Asymmetric Prediction Works — BabyZWM (arXiv:2604.10333v3)
    # ------------------------------------------------------------------
    benchmarks = [
        "TAP-Vid Flow\n(Optical Flow)",
        "UniQA-3D Depth\n(Relative Depth)",
        "Intuitive Physics\n(MSE & LPIPS)",
    ]
    x = np.arange(len(benchmarks))
    w = 0.25

    # Values from arXiv:2604.10333v3 Tables S7, S9, S17, S22
    vjepa2 = [21.5, 68.0, 37.0]         # Baby-V-JEPA2-L: Flow 21.5%, Depth 68.0%, Physics feat 37.0%
    zwm_170m = [61.6, 94.2, 94.0]       # BabyZWM-170M: Flow 61.6%, Depth 94.2%, Physics MSE 94.0%
    zwm_1b = [65.0, 89.3, 95.0]         # BabyZWM-1B: Flow 2-frame 65.0%, Depth 89.3%, Physics MSE 95.0%

    ax_b.bar(x - w, vjepa2, width=w, color="#94a3b8", label="Baby V-JEPA2-L", zorder=3)
    ax_b.bar(x, zwm_170m, width=w, color="#0ea5e9", label="BabyZWM-170M (Asym.)", zorder=3)
    ax_b.bar(x + w, zwm_1b, width=w, color="#1d4ed8", label="BabyZWM-1B (Asym.)", zorder=3)

    # Hatched extension caps for exact full-video (70.1%) and LPIPS (98% / 99%) metrics
    ax_b.bar(x[0] + w, 70.1 - 65.0, bottom=65.0, width=w, color="none",
             edgecolor="#1d4ed8", hatch="///", linewidth=1.2, zorder=4)
    ax_b.bar(x[2], 98.0 - 94.0, bottom=94.0, width=w, color="none",
             edgecolor="#0ea5e9", hatch="///", linewidth=1.2, zorder=4)
    ax_b.bar(x[2] + w, 99.0 - 95.0, bottom=95.0, width=w, color="none",
             edgecolor="#1d4ed8", hatch="///", linewidth=1.2, zorder=4)

    # UniQA-3D local 50% chance line (Table S9)
    ax_b.plot([x[1] - 1.65 * w, x[1] + 1.65 * w], [50.0, 50.0],
              color="#b91c1c", linestyle="--", linewidth=1.3, zorder=5)
    ax_b.text(x[1] - 1.55 * w, 51.8, "50% chance", color="#b91c1c", fontsize=7.8,
              fontweight="bold", ha="left", va="bottom",
              bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.88))

    # Direct value labels — clean inside-bar + top-cap pairing so zero labels collide
    for idx, val in enumerate(vjepa2):
        ax_b.text(x[idx] - w, val + 1.8, f"{val:.1f}%", ha="center", va="bottom",
                  fontsize=8.3, color="#334155", fontweight="bold")

    # TAP-Vid Flow
    ax_b.text(x[0], 61.6 + 1.8, "61.6%", ha="center", va="bottom", fontsize=8.3,
              color="#0369a1", fontweight="bold")
    ax_b.text(x[0] + w, 58.0, "65.0%", ha="center", va="center", fontsize=7.9,
              color="white", fontweight="bold", zorder=5)
    ax_b.text(x[0] + w, 70.1 + 1.8, "70.1%\n(full-vid)", ha="center", va="bottom",
              fontsize=7.6, color="#1e3a8a", fontweight="bold", linespacing=1.1)

    # UniQA-3D Depth
    ax_b.text(x[1], 94.2 + 1.8, "94.2%", ha="center", va="bottom", fontsize=8.3,
              color="#0369a1", fontweight="bold")
    ax_b.text(x[1] + w, 89.3 + 1.8, "89.3%", ha="center", va="bottom", fontsize=8.3,
              color="#1e3a8a", fontweight="bold")

    # Intuitive Physics (MSE inside solid bar, LPIPS above hatched cap — crisp and zero overlap!)
    ax_b.text(x[2], 84.0, "94%\nMSE", ha="center", va="center", fontsize=7.5,
              color="white", fontweight="bold", linespacing=1.1, zorder=5)
    ax_b.text(x[2], 98.0 + 1.8, "98%\nLPIPS", ha="center", va="bottom", fontsize=7.6,
              color="#0369a1", fontweight="bold", linespacing=1.05)

    ax_b.text(x[2] + w, 85.0, "95%\nMSE", ha="center", va="center", fontsize=7.5,
              color="white", fontweight="bold", linespacing=1.1, zorder=5)
    ax_b.text(x[2] + w, 99.0 + 1.8, "99%\nLPIPS", ha="center", va="bottom", fontsize=7.6,
              color="#1e3a8a", fontweight="bold", linespacing=1.05)

    ax_b.set_xticks(x)
    ax_b.set_xticklabels(benchmarks)
    ax_b.set_ylim(0, 120)
    ax_b.set_ylabel("Accuracy / Flow Score (%)")
    ax_b.set_title("B. Continuous Asymmetric Prediction Works (BabyZWM)", loc="left", pad=10)
    ax_b.grid(axis="y", color="#e2e8f0", linewidth=0.8, zorder=0)
    ax_b.set_axisbelow(True)

    hatched_patch = mpatches.Patch(facecolor="white", edgecolor="#334155", hatch="///",
                                   label="Hatched cap: Full-vid / LPIPS")
    handles_b, labels_b = ax_b.get_legend_handles_labels()
    handles_b.append(hatched_patch)
    labels_b.append("Hatched cap: Full-vid / LPIPS")
    ax_b.legend(handles=handles_b, labels=labels_b, loc="upper left", frameon=True,
                facecolor="white", edgecolor="#e2e8f0", fontsize=8.0, ncol=1)

    # ------------------------------------------------------------------
    # Panel B (Inset Sub-Panel): BabyZWM-170M Masking Asymmetry Ablation (Table S18)
    # ------------------------------------------------------------------
    ablation_labels = [
        "Symmetric 45%–45%",   # Table S18: feature-NN flow 12.7%, native 48.2%
        "Symmetric 90%–90%",   # Table S18: feature-NN flow 34.4%, native 54.2%
        "Asymmetric 0%–90%",   # Table S18: feature-NN flow 52.6%, native 61.6%
    ]
    fnn_flow = [12.7, 34.4, 52.6]
    nat_flow = [48.2, 54.2, 61.6]
    ya = np.arange(len(ablation_labels))
    h_ab = 0.34

    b_sub_fnn = ax_b_sub.barh(ya - h_ab / 2, fnn_flow, height=h_ab, color="#0ea5e9", zorder=3)
    b_sub_nat = ax_b_sub.barh(ya + h_ab / 2, nat_flow, height=h_ab, color="#1d4ed8", zorder=3)
    for idx_bar, (bf, bn) in enumerate(zip(b_sub_fnn, b_sub_nat)):
        if idx_bar < 2:
            bf.set_alpha(0.35 if idx_bar == 0 else 0.58)
            bn.set_alpha(0.30 if idx_bar == 0 else 0.55)

    for yi, vf, vn in zip(ya, fnn_flow, nat_flow):
        ax_b_sub.text(vf + 1.0, yi - h_ab / 2, f"{vf:.1f}%", va="center", ha="left",
                      fontsize=8.2, color="#0f172a",
                      fontweight="bold" if yi == 2 else "normal")
        ax_b_sub.text(vn + 1.0, yi + h_ab / 2, f"{vn:.1f}%", va="center", ha="left",
                      fontsize=8.2, color="#334155",
                      fontweight="bold" if yi == 2 else "normal")

    ax_b_sub.set_yticks(ya)
    ax_b_sub.set_yticklabels(ablation_labels, fontsize=8.6)
    ax_b_sub.get_yticklabels()[2].set_fontweight("bold")
    ax_b_sub.get_yticklabels()[2].set_color("#0369a1")
    ax_b_sub.set_xlim(0, 72)
    ax_b_sub.set_ylim(-0.55, 2.65)
    ax_b_sub.set_xlabel("TAP-Vid-DAVIS Flow Score (%)")
    ax_b_sub.set_title("B-Inset. BabyZWM-170M Masking Asymmetry Ablation (Table S18)",
                       loc="left", fontsize=10.0, pad=18)
    ax_b_sub.grid(axis="x", color="#e2e8f0", linewidth=0.8, zorder=0)
    ax_b_sub.set_axisbelow(True)
    # Explicit solid legend swatches matching the two metrics
    sub_handles = [
        mpatches.Patch(color="#0ea5e9", label="Feature-NN Flow (%)"),
        mpatches.Patch(color="#1d4ed8", label="Native Flow (%)"),
    ]
    ax_b_sub.legend(handles=sub_handles, loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=2,
                    frameon=False, fontsize=8.0)

    fig.suptitle(
        "Empirical Baseline Evidence: Passive 1-FPS Captioning vs. Continuous Asymmetric World Prediction",
        fontsize=13, fontweight="bold", y=0.98
    )
    fig.text(
        0.5, 0.012,
        "Sources: EgoBabyVLM (arXiv:2605.19130v1 Tables 2, 3, 4a; 3-seed mean ± SD) & "
        "BabyZWM (arXiv:2604.10333v3 Tables S7, S9, S17, S18, S22).",
        ha="center", fontsize=8.5, color="#475569"
    )
    fig.subplots_adjust(left=0.16, right=0.975, top=0.89, bottom=0.09)
    fig.savefig(OUT_DIR / "egobabyvlm_baselines.png", dpi=200, facecolor="white")
    plt.close(fig)


def plot_juno_storage_quotas() -> None:
    """Figure 2: Live UTD Juno storage saturation, policy boundaries, and BabyView 2025.1 scale gap."""
    fig = plt.figure(figsize=(15.8, 8.0))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.18], height_ratios=[1.05, 1.0],
                          wspace=0.30, hspace=0.44)

    ax_a = fig.add_subplot(gs[:, 0])
    gs_b_top = gs[0, 1].subgridspec(2, 1, hspace=0.72)
    ax_home = fig.add_subplot(gs_b_top[0, 0])
    ax_work = fig.add_subplot(gs_b_top[1, 0])
    ax_b2 = fig.add_subplot(gs[1, 1])

    # ------------------------------------------------------------------
    # Panel A: Live Quota Saturation & Policy Boundaries (Measured 2026-12-28 UTC)
    # ------------------------------------------------------------------
    tiers = [
        {
            "label": "/scratch/juno/dal503972\n(Weka scratch)",
            "pct_soft": 0.0002,   # 0.055 GB / 30,000 GB (30 TB decimal SI)
            "color": "#0ea5e9",
            "callout": "0.055 GB / 30 TB (30,000 GB, <0.01%)\n30-day purge (Aug 2026 policy), unbacked",
        },
        {
            "label": "/groups/yding\n(Io 2× shared lab)",
            "pct_soft": 86.70,    # 867 GB / 1,000 GB (1.0 TB decimal SI)
            "color": "#f59e0b",
            "callout": "867 / 1,000 GB (1.0 TB: 86.7% soft, 78.8% hard)\nShared drwxrws--- — DMSP restricted",
        },
        {
            "label": "/work/dal503972\n(Io 2× daily backup)",
            "pct_soft": 90.78,    # 908 GB / 1,000 GB (1.0 TB decimal SI)
            "color": "#ea580c",
            "callout": "908 / 1,000 GB (1.0 TB: 90.8% soft, 82.5% hard)\n1.7M / 3.0M inodes; 11 legacy dirs",
        },
        {
            "label": "/home/dal503972\n(Io 3× daily backup)",
            "pct_soft": 109.88,   # 55.0 GB / 50.0 GB soft (55.0 GB hard = 99.89%)
            "color": "#dc2626",
            "callout": "55.0 / 50.0 GB soft (109.9%) | 55.0 GB hard (99.9%)\nCRITICAL — 0.11% below write lock",
        },
    ]

    ya = np.arange(len(tiers))
    pcts = [t["pct_soft"] for t in tiers]
    colors_a = [t["color"] for t in tiers]

    ax_a.axvspan(100.0, 110.0, color="#fee2e2", alpha=0.55, zorder=0)
    ax_a.axvline(100.0, color="#b91c1c", linestyle="--", linewidth=1.3, zorder=2)
    ax_a.axvline(110.0, color="#7f1d1d", linestyle=":", linewidth=1.5, zorder=2)
    ax_a.text(99.0, 3.55, "100% Soft Quota", color="#b91c1c", fontsize=8.3,
              fontweight="bold", ha="right", va="bottom")
    ax_a.text(111.0, 3.55, "110% Hard Limit", color="#7f1d1d", fontsize=8.3,
              fontweight="bold", ha="left", va="bottom")

    ax_a.barh(ya, pcts, height=0.52, color=colors_a, edgecolor="none", zorder=3)
    ax_a.plot(0.5, 0, marker="|", color="#0ea5e9", markersize=14, mew=2.5, zorder=4)

    for yi, t in enumerate(tiers):
        if yi == 0:
            ax_a.text(3.0, yi, t["callout"], va="center", ha="left", fontsize=8.2,
                      color="#0f172a", linespacing=1.25,
                      bbox=dict(boxstyle="round,pad=0.32", fc="#f0f9ff", ec="#bae6fd"))
        else:
            ax_a.text(3.0, yi, t["callout"], va="center", ha="left", fontsize=8.1,
                      color="#ffffff" if yi != 1 else "#0f172a",
                      fontweight="bold" if yi == 3 else "normal",
                      linespacing=1.25,
                      bbox=dict(boxstyle="round,pad=0.25",
                                fc="#7f1d1d" if yi == 3 else ("#9a3412" if yi == 2 else "#fef3c7"),
                                ec="none", alpha=0.88))

    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([t["label"] for t in tiers], fontsize=9.0)
    ax_a.set_xlim(0, 128)
    ax_a.set_ylim(-0.6, 3.88)
    ax_a.set_xlabel("Live Usage (% of Soft Quota)")
    ax_a.set_title("A. Live Quota Saturation & Policy Boundaries (2026-12-28 UTC)", loc="left", pad=10)
    ax_a.grid(axis="x", color="#e2e8f0", linewidth=0.8, zorder=0)
    ax_a.set_axisbelow(True)

    dmsp_note = (
        "DMSP 15815 & UTD Policy Boundaries:\n"
        "• Juno storage is NOT encrypted at rest by default — pre-staging check required.\n"
        "• Scratch purge shortened from 45d (May '25 docs) to 30d (Aug '26 email); touch banned."
    )
    ax_a.text(
        0.5, -0.145, dmsp_note, transform=ax_a.transAxes, ha="center", va="top",
        fontsize=8.0, color="#334155", linespacing=1.3,
        bbox=dict(boxstyle="round,pad=0.4", fc="#f8fafc", ec="#cbd5e1")
    )

    # ------------------------------------------------------------------
    # Panel B1 (Top): /home (55.0 GB) & /work (908 GB) Breakdowns
    # ------------------------------------------------------------------
    home_parts = [
        (".cache/hf\n18.5", 18.47, "#ef4444"),
        ("pip\n12.5", 12.48, "#f97316"),
        ("uv\n10.3", 10.28, "#f59e0b"),
        (".conda\n10.8", 10.75, "#8b5cf6"),
        ("other\n3.0", 3.02, "#94a3b8"),
    ]
    left = 0.0
    for lbl, val, col in home_parts:
        ax_home.barh(0, val, left=left, height=0.56, color=col, edgecolor="white", linewidth=1.2)
        if val >= 8.0:
            ax_home.text(left + val / 2, 0, lbl, ha="center", va="center",
                         fontsize=7.9, color="white", fontweight="bold", linespacing=1.1)
        else:
            ax_home.text(left + val / 2, 0.36, "other 3.0", ha="center", va="bottom",
                         fontsize=7.6, color="#475569")
        left += val
    ax_home.axvline(50.0, color="#b91c1c", linestyle="--", linewidth=1.2)
    ax_home.text(49.5, -0.35, "Soft 50 GB", color="#b91c1c", fontsize=7.6,
                 ha="right", va="top", fontweight="bold")
    ax_home.text(55.8, 0, "55.0 GB\n(~53 GB movable/purgeable)", va="center", ha="left",
                 fontsize=8.0, color="#991b1b", fontweight="bold", linespacing=1.15)
    ax_home.set_xlim(0, 78)
    ax_home.set_ylim(-0.62, 0.72)
    ax_home.set_yticks([0])
    ax_home.set_yticklabels(["/home\n(55.0 GB)"])
    ax_home.set_xlabel("GB", fontsize=8.5, labelpad=1)
    ax_home.set_title("B1. /home & /work Breakdowns (Reclaimable vs. Retained)", loc="left", pad=10)
    ax_home.grid(axis="x", color="#e2e8f0", linewidth=0.7, zorder=0)

    # /work breakdown (908 GB total): reclaimable legacy ~637 GB, retained ~130 GB, phase4_restricted 140 GB
    work_parts = [
        ("Reclaimable legacy\n(~637 GB: phase4_pub, nursery, phase3, ...)", 636.93, "#fb923c"),
        ("~130", 130.68, "#2563eb"),
        ("140", 140.20, "#0d9488"),
    ]
    left = 0.0
    centers_work = []
    for lbl, val, col in work_parts:
        ax_work.barh(0, val, left=left, height=0.56, color=col, edgecolor="white", linewidth=1.2)
        centers_work.append(left + val / 2)
        ax_work.text(left + val / 2, 0, lbl, ha="center", va="center",
                     fontsize=7.8, color="white", fontweight="bold", linespacing=1.15)
        left += val

    # Clean callouts above the narrow blue & teal segments, staying completely left of x=1000
    ax_work.annotate("Retained\n(~130 GB)", xy=(centers_work[1], 0.28),
                     xytext=(centers_work[1] - 105, 0.45), ha="center", va="bottom",
                     fontsize=7.7, color="#1d4ed8", fontweight="bold", linespacing=1.05,
                     arrowprops=dict(arrowstyle="->", color="#2563eb", lw=0.9))
    ax_work.annotate("phase4_restricted\n(140 GB ≠ BV-main)", xy=(centers_work[2], 0.28),
                     xytext=(centers_work[2] - 12, 0.45), ha="center", va="bottom",
                     fontsize=7.7, color="#0f766e", fontweight="bold", linespacing=1.05,
                     arrowprops=dict(arrowstyle="->", color="#0d9488", lw=0.9))

    ax_work.axvline(1000.0, color="#b91c1c", linestyle="--", linewidth=1.2)
    ax_work.text(1010.0, 0.0, "Soft 1.0 TB\n(1,000 GB)", color="#b91c1c", fontsize=7.7,
                 ha="left", va="center", fontweight="bold", linespacing=1.1)
    ax_work.text(908.0, -0.35, "908 GB used", color="#334155", fontsize=7.8, ha="right", va="top")
    ax_work.set_xlim(0, 1180)
    ax_work.set_ylim(-0.62, 0.92)
    ax_work.set_yticks([0])
    ax_work.set_yticklabels(["/work\n(908 GB)"])
    ax_work.set_xlabel("GB (up to ~637 GB legacy reclaimable after review)", fontsize=8.5, labelpad=2)
    ax_work.grid(axis="x", color="#e2e8f0", linewidth=0.7, zorder=0)

    # ------------------------------------------------------------------
    # Panel B2 (Bottom): BabyView 2025.1 Scale Gap vs. Work (1 TB) & Saturn Tiers (10/20/30 TB)
    # ------------------------------------------------------------------
    scale_items = [
        ("Current /work Soft Quota", 1.0, "#ea580c", "1.0 TB (1,000 GB) — cannot hold BV-main"),
        ("UTD Saturn: Starter", 10.0, "#60a5fa", "10 TB (PI-sponsored NAS)"),
        ("BabyView 2025.1 DMSP Ceiling", 15.0, "#7c3aed", "Up to 15 TB (4,610 recordings, ~868 h)"),
        ("UTD Saturn: Extended", 20.0, "#3b82f6", "20 TB"),
        ("UTD Saturn: High Activity", 30.0, "#1d4ed8", "30 TB"),
    ]
    ys = np.arange(len(scale_items))
    vals_tb = [s[1] for s in scale_items]
    cols_tb = [s[2] for s in scale_items]
    lbls_tb = [s[0] for s in scale_items]

    ax_b2.barh(ys, vals_tb, height=0.58, color=cols_tb, zorder=3)
    for yi, (_, val, _, note) in enumerate(scale_items):
        ax_b2.text(val + 0.5, yi, note, va="center", ha="left", fontsize=8.2,
                   color="#0f172a", fontweight="bold" if "BabyView" in lbls_tb[yi] else "normal")

    ax_b2.set_yticks(ys)
    ax_b2.set_yticklabels(lbls_tb, fontsize=8.8)
    ax_b2.get_yticklabels()[2].set_fontweight("bold")
    ax_b2.get_yticklabels()[2].set_color("#5b21b6")
    ax_b2.set_xlim(0, 39)
    ax_b2.set_xlabel("Storage Capacity (TB)")
    ax_b2.set_title("B2. BabyView 2025.1 Scale Gap vs. Work (1 TB) & UTD Saturn Tiers", loc="left", pad=8)
    ax_b2.grid(axis="x", color="#e2e8f0", linewidth=0.8, zorder=0)
    ax_b2.set_axisbelow(True)

    fig.suptitle(
        "UTD Juno Storage Saturation, Cleanup Reclaim & BabyView 2025.1 Capacity Gap",
        fontsize=13, fontweight="bold", y=0.98
    )
    fig.text(
        0.5, 0.015,
        "Sources: Live read-only ssh juno (juno-l-02, 2026-12-28 UTC: mfsgetquota -H, mfsdirinfo), "
        "UTD Juno/Saturn docs, HPC Staff Notice (2026-08-25), & Databrary 15815 DMSP.",
        ha="center", fontsize=8.5, color="#475569"
    )
    fig.subplots_adjust(left=0.145, right=0.975, top=0.90, bottom=0.195)
    fig.savefig(OUT_DIR / "juno_storage_quotas.png", dpi=200, facecolor="white")
    plt.close(fig)


def plot_experimental_roadmap_controls() -> None:
    """Figure 3: Two-Regime experimental design, 5-Rung verification ladder & Q4 controls (zero fake scores)."""
    fig = plt.figure(figsize=(16.2, 8.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.04], wspace=0.14)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # ------------------------------------------------------------------
    # Panel A: Two-Regime Strategy (Regime A First vs. Open Regime B Candidates)
    # ------------------------------------------------------------------
    ax_a.set_xlim(0, 6.2)
    ax_a.set_ylim(0, 5.1)
    ax_a.axis("off")
    ax_a.set_title("A. Two-Regime Strategy: Verified Capabilities & Open Decisions", loc="left", pad=8)

    col_headers = [
        "Regime / Candidate",
        "Real Infant\nSpeech",
        "Touch /\nForce / Mass",
        "Active vs.\nYoked Control",
        "Zero Telephoto /\nSplit Confounds",
        "External\nCredibility",
    ]
    col_x = [0.0, 1.75, 2.64, 3.53, 4.42, 5.31]
    col_w = [1.70, 0.85, 0.85, 0.85, 0.85, 0.85]

    for cx, cw, ch in zip(col_x, col_w, col_headers):
        rect = FancyBboxPatch((cx, 4.38), cw, 0.52, boxstyle="round,pad=0.02,rounding_size=0.05",
                              fc="#1e293b", ec="none")
        ax_a.add_patch(rect)
        ax_a.text(cx + cw / 2, 4.64, ch, ha="center", va="center", color="white",
                  fontsize=8.2, fontweight="bold", linespacing=1.15)

    tone = {
        "yes": ("#d1fae5", "#065f46", "#6ee7b7"),
        "partial": ("#fef3c7", "#92400e", "#fcd34d"),
        "no": ("#f1f5f9", "#475569", "#cbd5e1"),
        "earn": ("#ede9fe", "#5b21b6", "#c4b5fd"),
    }

    rows = [
        {
            "title": "Regime A:\nBabyView 2025.1\n+ 200 Hz IMU + Audio",
            "badge": "EXECUTED FIRST",
            "badge_fc": "#047857",
            "meta": "965 h | 32 children\n4,685 IMU | ~12% aligned",  # Redivis v1.0 & EgoBabyVLM
            "row_fc": "#ecfdf5",
            "row_ec": "#059669",
            "cells": [
                ("Yes\n(~863 h Eng)", "yes"),
                ("No\n(p.7 gap)", "no"),
                ("Partial\n(IMU pred.)", "partial"),
                ("Yes\n(Headcam)", "yes"),
                ("High\n(EgoBabyVLM)", "yes"),
            ],
        },
        {
            "title": "Regime B Opt 1:\n3rd-Party Tactile Video\n(Octopi / VTV)",
            "badge": "OPEN — NOT LOCKED",
            "badge_fc": "#b45309",
            "meta": "Real visuo-tactile\n& physical properties",
            "row_fc": "#fffbeb",
            "row_ec": "#d97706",
            "cells": [
                ("No", "no"),
                ("Yes\n(Real touch)", "yes"),
                ("Limited\n(Recorded)", "partial"),
                ("Yes\n(3rd-party)", "yes"),
                ("High\n(3rd-party)", "yes"),
            ],
        },
        {
            "title": "Regime B Opt 2:\n3rd-Party 3D Sim\n(MIMo v2 / TDW / BEH.)",
            "badge": "OPEN — NOT LOCKED",
            "badge_fc": "#b45309",
            "meta": "Physics + active\nembodied agency",
            "row_fc": "#fffbeb",
            "row_ec": "#d97706",
            "cells": [
                ("No", "no"),
                ("Yes\n(Sim force)", "yes"),
                ("Full\n(Active/Yoked)", "yes"),
                ("Yes\n(3rd-party)", "yes"),
                ("High\n(3rd-party)", "yes"),
            ],
        },
        {
            "title": "Regime B Opt 3:\nRebuilt Confound-Free\nPhysical Sim",
            "badge": "OPEN — NOT LOCKED",
            "badge_fc": "#b45309",
            "meta": "Unseen rooms/objs\n0→100% noise sweep",
            "row_fc": "#fffbeb",
            "row_ec": "#d97706",
            "cells": [
                ("No", "no"),
                ("Yes\n(Sim force)", "yes"),
                ("Full\n(Active/Yoked)", "yes"),
                ("Strict Audit\n(0°–24° fix)", "partial"),
                ("Must Be\nEarned", "earn"),
            ],
        },
    ]

    row_y_top = [3.26, 2.22, 1.18, 0.14]
    row_h = 0.94

    for ry, r in zip(row_y_top, rows):
        card = FancyBboxPatch((col_x[0], ry), col_w[0], row_h,
                              boxstyle="round,pad=0.02,rounding_size=0.06",
                              fc=r["row_fc"], ec=r["row_ec"], lw=1.6)
        ax_a.add_patch(card)
        badge = FancyBboxPatch((col_x[0] + 0.05, ry + row_h - 0.23), col_w[0] - 0.10, 0.19,
                               boxstyle="round,pad=0.01,rounding_size=0.04",
                               fc=r["badge_fc"], ec="none")
        ax_a.add_patch(badge)
        ax_a.text(col_x[0] + col_w[0] / 2, ry + row_h - 0.135, r["badge"],
                  ha="center", va="center", color="white", fontsize=7.2, fontweight="bold")
        ax_a.text(col_x[0] + 0.06, ry + 0.44, r["title"], ha="left", va="center",
                  fontsize=8.0, fontweight="bold", color="#0f172a", linespacing=1.15)
        ax_a.text(col_x[0] + 0.06, ry + 0.12, r["meta"], ha="left", va="center",
                  fontsize=7.3, color="#475569", linespacing=1.1)

        for cx, cw, (txt, cat) in zip(col_x[1:], col_w[1:], r["cells"]):
            fc, tc, ec = tone[cat]
            cell = FancyBboxPatch((cx, ry + 0.06), cw, row_h - 0.12,
                                  boxstyle="round,pad=0.02,rounding_size=0.05",
                                  fc=fc, ec=ec, lw=1.0)
            ax_a.add_patch(cell)
            ax_a.text(cx + cw / 2, ry + row_h / 2, txt, ha="center", va="center",
                      fontsize=7.9, color=tc, fontweight="bold", linespacing=1.2)

    # ------------------------------------------------------------------
    # Panel B: 5-Rung Verification Ladder & Q4 Anti-Shortcut Control Matrix
    # ------------------------------------------------------------------
    ax_b.set_xlim(0, 10.0)
    ax_b.set_ylim(0, 10.3)
    ax_b.axis("off")
    ax_b.set_title("B. 5-Rung Verification Ladder & Q4 Anti-Shortcut Control Matrix", loc="left", pad=8)

    ax_b.text(0.05, 10.05, "5-Rung Verification Ladder (Sequential Causal Escalation)",
              fontsize=9.5, fontweight="bold", color="#1e293b", va="top")

    rungs = [
        ("Rung 0", "Pre-Train Lag & Signal Check",
         "Measure -5s..+5s linear lag curves (IMU, residual flow, prosody) across BabyView utterances.",
         "#f1f5f9", "#475569"),
        ("Rung 1", "Unplugged Vision (Flow / Depth / Seg)",
         "Train Video-only vs. +ΔIMU; unplug IMU at test time → TAP-Vid Flow, UniQA-3D Depth, SpelkeBench.",
         "#eff6ff", "#1d4ed8"),
        ("Rung 2", "Machine-DevBench Slopes & Grammar Safety",
         "10%→100% unique-hour slopes (cues unplugged) + Zorro / LT-Swap + Causal Norton vs. InfoNCE.",
         "#ecfeff", "#0e7490"),
        ("Rung 3", "Regime B Non-Visual Physics & Noise Sweep",
         "Same predictive architecture on Touch/Force/Mass (unseen objects) + 0%→100% noise sweep.",
         "#fffbeb", "#b45309"),
        ("Rung 4", "Q5 Causal Proof (Mechanistic & Statistical)",
         "Model stitching (sensor encoder → video-only head), checkpoint order, clustered CIs, MDE, TOST+BF.",
         "#ecfdf5", "#047857"),
    ]

    ry_positions = [8.85, 7.82, 6.79, 5.76, 4.73]
    for i, (tag, heading, desc, fc, ec) in enumerate(rungs):
        y0 = ry_positions[i]
        box = FancyBboxPatch((0.05, y0), 9.85, 0.85,
                             boxstyle="round,pad=0.02,rounding_size=0.08",
                             fc=fc, ec=ec, lw=1.3)
        ax_b.add_patch(box)
        pill = FancyBboxPatch((0.18, y0 + 0.19), 1.08, 0.46,
                              boxstyle="round,pad=0.02,rounding_size=0.06",
                              fc=ec, ec="none")
        ax_b.add_patch(pill)
        ax_b.text(0.72, y0 + 0.42, tag, ha="center", va="center", color="white",
                  fontsize=8.1, fontweight="bold")
        ax_b.text(1.42, y0 + 0.58, heading, ha="left", va="center", color="#0f172a",
                  fontsize=8.5, fontweight="bold")
        ax_b.text(1.42, y0 + 0.22, desc, ha="left", va="center", color="#334155",
                  fontsize=7.35)
        if i < len(rungs) - 1:
            ax_b.annotate("", xy=(0.72, ry_positions[i + 1] + 0.86), xytext=(0.72, y0 - 0.01),
                          arrowprops=dict(arrowstyle="->", color="#64748b", lw=1.4))

    ax_b.text(0.05, 4.35, "Q4 Anti-Shortcut Control Arms (Matched Hours, FLOPs/Token, Splits & Seeds)",
              fontsize=9.5, fontweight="bold", color="#1e293b", va="top")

    # Wrapped 2-line descriptions so every word fits comfortably inside its card
    q4_arms = [
        ("1. Video-Only Baseline",
         "Matched K-frame BabyZWM-style + LeJEPA/\nSIGReg; isolates continuous video gains."),
        ("2. Optical-Flow Control",
         "Tests whether 200 Hz head IMU beats pure\npixel-motion filtering on real clips."),
        ("3. Placebo Noise Sensor",
         "Same architecture & tokens fed matched-\nstatistics noise (rules out FLOPs shortcut)."),
        ("4. Linear Time-Shift",
         "Non-wrapping temporal shift / yoked cue\n(preserves marginals, breaks synchrony)."),
        ("5. Causal Pre-Onset",
         "Mask S[clip > word_time] = -∞; blocks\nbackward reactive-gaze / head-turn leak."),
        ("6. 2×2 Cue Withdrawal",
         "Train (±Cue) × Test (±Cue) separates live\nreadout crutch from permanent transfer."),
    ]

    for idx, (arm_name, arm_desc) in enumerate(q4_arms):
        col_i = idx % 2
        row_i = idx // 2
        bx = 0.05 + col_i * 4.98
        by = 2.82 - row_i * 1.32
        card = FancyBboxPatch((bx, by), 4.86, 1.14,
                              boxstyle="round,pad=0.02,rounding_size=0.07",
                              fc="#f8fafc", ec="#94a3b8", lw=1.05)
        ax_b.add_patch(card)
        ax_b.text(bx + 0.14, by + 0.85, arm_name, ha="left", va="center",
                  fontsize=8.3, fontweight="bold", color="#0f172a")
        ax_b.text(bx + 0.14, by + 0.36, arm_desc, ha="left", va="center",
                  fontsize=7.4, color="#334155", linespacing=1.25)

    fig.suptitle(
        "Experimental Roadmap: Two-Regime Execution, 5-Rung Verification Ladder & Q4 Controls",
        fontsize=13, fontweight="bold", y=0.97
    )
    fig.text(
        0.5, 0.015,
        "Sources: docs/design.md (Sections 4–7), Redivis BabyView IMU v1.0 (4,685 files, 32 children, 965 h), "
        "EgoBabyVLM (863 h Eng), & BabyZWM p. 7 boundary. All Regime B candidates remain OPEN.",
        ha="center", fontsize=8.5, color="#475569"
    )
    fig.subplots_adjust(left=0.02, right=0.985, top=0.89, bottom=0.065)
    fig.savefig(OUT_DIR / "experimental_roadmap_controls.png", dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot_egobabyvlm_and_babyzwm()
    plot_juno_storage_quotas()
    plot_experimental_roadmap_controls()
    print(f"Saved 3 planning figures to {OUT_DIR}")
