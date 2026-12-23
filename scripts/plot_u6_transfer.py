"""Plot Step U6 Part 2: Konkle 60-Object Transfer, DevBench LWL, and THINGS RSA."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CONDITIONS = ["V+G+B", "V+G", "V", "CLIP-Global", "BabyLLaVA-Nursery"]
COLORS = {
    "V+G+B": "#1b9e77",
    "V+G": "#386cb0",
    "V": "#7570b3",
    "CLIP-Global": "#d95f02",
    "BabyLLaVA-Nursery": "#e7298a",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("outputs/runs/unified_u6_transfer"))
    parser.add_argument("--backbone-label", type=str, default="dinov2-base (U3)")
    args = parser.parse_args()

    root = args.root
    data = json.loads((root / "u6_devbench_transfer.json").read_text(encoding="utf-8"))
    counts = data["counts"]
    conds = data["conditions"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), dpi=180)
    x = np.arange(len(CONDITIONS))

    # Panel A: Konkle 60-Object 4-Choice (both 1-word->4-image and legacy 1-image->4-word)
    ax = axes[0]
    has_w2i = all("konkle_w2i_acc" in conds[c] for c in CONDITIONS)
    if has_w2i:
        w = 0.36
        for idx, (key, label, hatch, alpha) in enumerate([
            ("konkle_w2i_acc", "1 word → 4 images (Frank '26)", "", 0.92),
            ("konkle_acc", "1 image → 4 words (legacy)", "//", 0.55),
        ]):
            means = [conds[c][key]["mean"] for c in CONDITIONS]
            cis = [conds[c][key]["ci95"] for c in CONDITIONS]
            off = -w / 2 if idx == 0 else w / 2
            bars = ax.bar(
                x + off,
                means,
                width=w,
                yerr=cis,
                capsize=3,
                color=[COLORS[c] for c in CONDITIONS],
                alpha=alpha,
                hatch=hatch,
                edgecolor="#222222",
                linewidth=0.7,
                label=label,
            )
            for b, m, ci in zip(bars, means, cis):
                ax.text(b.get_x() + b.get_width() / 2, m + ci + 1.2, f"{m:.1f}", ha="center", va="bottom", fontsize=7.0)
    else:
        means = [conds[c]["konkle_acc"]["mean"] for c in CONDITIONS]
        cis = [conds[c]["konkle_acc"]["ci95"] for c in CONDITIONS]
        bars = ax.bar(x, means, yerr=cis, capsize=4, color=[COLORS[c] for c in CONDITIONS], edgecolor="#222222", linewidth=0.8)
        for b, m, ci in zip(bars, means, cis):
            ax.text(b.get_x() + b.get_width() / 2, m + ci + 1.5, f"{m:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax.axhline(25.0, color="#666666", linestyle="--", linewidth=1.0, label="Chance (25%)")
    ax.set_xticks(x)
    ax.set_xticklabels(CONDITIONS, rotation=20, ha="right", fontsize=8.5)
    ax.set_ylim(0, 98)
    ax.set_ylabel("4-Choice Accuracy (%)")
    ax.set_title(f"A. Konkle 60-Object Photos\n({counts['konkle_trials']} trials/direction, extras removed)")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(frameon=True, fontsize=7.6, loc="upper right")

    # Panel B: DevBench LWL 2-Choice
    ax = axes[1]
    means = [conds[c]["lwl_acc"]["mean"] for c in CONDITIONS]
    cis = [conds[c]["lwl_acc"]["ci95"] for c in CONDITIONS]
    bars = ax.bar(x, means, yerr=cis, capsize=4, color=[COLORS[c] for c in CONDITIONS], edgecolor="#222222", linewidth=0.8)
    ax.axhline(50.0, color="#666666", linestyle="--", linewidth=1.0, label="Chance (50%)")
    for b, m, ci in zip(bars, means, cis):
        ax.text(b.get_x() + b.get_width() / 2, m + ci + 1.5, f"{m:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(CONDITIONS, rotation=20, ha="right", fontsize=8.5)
    ax.set_ylim(0, 108)
    ax.set_ylabel("2-Choice Accuracy (%)")
    ax.set_title(f"B. DevBench Looking-While-Listening\n({counts['lwl_trials']} trials across {counts['lwl_unique_nouns']} nouns)")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(frameon=True, fontsize=8.5, loc="lower left")

    # Panel C: DevBench THINGS Human Similarity RSA (Visual & Lexical)
    ax = axes[2]
    w = 0.36
    for idx, (key, label, hatch, alpha) in enumerate([
        ("things_vis_rho", f"Visual-Concept RSA (n={counts['things_vis_nouns']})", "", 0.92),
        ("things_lex_rho", f"Lexical RSA (n={counts['things_lex_nouns']})", "//", 0.55),
    ]):
        means = [conds[c][key]["mean"] for c in CONDITIONS]
        cis = [conds[c][key]["ci95"] for c in CONDITIONS]
        off = -w / 2 if idx == 0 else w / 2
        bars = ax.bar(
            x + off,
            means,
            width=w,
            yerr=cis,
            capsize=3,
            color=[COLORS[c] for c in CONDITIONS],
            alpha=alpha,
            hatch=hatch,
            edgecolor="#222222",
            linewidth=0.7,
            label=label,
        )
        for b, m, ci in zip(bars, means, cis):
            y_txt = m + ci + 0.012 if m >= 0 else m - ci - 0.012
            ax.text(
                b.get_x() + b.get_width() / 2,
                y_txt,
                f"{m:+.2f}",
                ha="center",
                va="bottom" if m >= 0 else "top",
                fontsize=7.3,
            )
    ax.axhline(0.0, color="#444444", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(CONDITIONS, rotation=20, ha="right", fontsize=8.5)
    ax.set_ylim(-0.08, 0.44)
    ax.set_ylabel("Spearman ρ vs. Human SPoSE Similarity")
    ax.set_title("C. DevBench THINGS Human Similarity RSA")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(frameon=True, fontsize=8, loc="upper right")

    fig.suptitle(f"Step U6: Zero-Shot Picture & DevBench Transfer (n630 {args.backbone_label}, Extras Removed, 5 Seeds)", fontsize=12, y=1.02)
    fig.tight_layout()
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "u6_devbench_transfer.png", dpi=200, bbox_inches="tight")
    fig.savefig(fig_dir / "u6_devbench_transfer.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
