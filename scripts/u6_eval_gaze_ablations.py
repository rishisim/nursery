"""Evaluate canonical Juno gaze-mechanism ablations on Konkle (both directions) & U1/U2."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None
import numpy as np
try:
    import torch
except ImportError:
    torch = None

from scipy import stats

ARMS = ["V", "V+G", "V+G_gaussian_only", "V+G_closeup_only", "V+G_noisy_gaze"]
ARM_COLORS = {
    "V": "#7570b3",
    "V+G": "#1b9e77",
    "V+G_gaussian_only": "#386cb0",
    "V+G_closeup_only": "#d95f02",
    "V+G_noisy_gaze": "#e7298a",
}


def plot_ablation_summary(summary: dict, out_dir: Path, backbone_label: str) -> None:
    if plt is None:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), dpi=180)
    x = np.arange(len(ARMS))
    labels = ["V\n(no gaze)", "V+G\n(full)", "Gaussian\nonly", "Close-up\nonly", "Noisy gaze\n(p=0.5, σ=0.15)"]
    w = 0.36

    # Panel A: Gaze-free Konkle (both directions)
    ax = axes[0]
    for idx, (k, lbl, hatch, alpha) in enumerate([
        ("konkle_w2i_acc", "1 word → 4 images (Frank '26)", "", 0.92),
        ("konkle_acc", "1 image → 4 words (legacy)", "//", 0.55),
    ]):
        means = [summary["arms"][a][k]["mean"] for a in ARMS]
        cis = [summary["arms"][a][k]["ci95"] for a in ARMS]
        off = -w / 2 if idx == 0 else w / 2
        bars = ax.bar(x + off, means, width=w, yerr=cis, capsize=3,
                      color=[ARM_COLORS[a] for a in ARMS], alpha=alpha,
                      hatch=hatch, edgecolor="#222222", linewidth=0.7, label=lbl)
        for b, m, ci in zip(bars, means, cis):
            ax.text(b.get_x() + b.get_width() / 2, m + ci + 1.2, f"{m:.1f}", ha="center", va="bottom", fontsize=7.2)
    ax.axhline(25.0, color="#666666", linestyle="--", linewidth=1.0, label="Chance (25%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylim(0, 96)
    ax.set_ylabel("4-Choice Accuracy (%)")
    ax.set_title("A. Gaze-Free Konkle 60-Object Transfer\n(extras removed at eval)")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(frameon=True, fontsize=7.5, loc="upper right")

    # Panel B: U1 Nouns & Actions
    ax = axes[1]
    for idx, (k, lbl, hatch, alpha) in enumerate([
        ("noun_acc", "U1 Nouns (test)", "", 0.92),
        ("action_acc", "U1 Actions (pooled)", "//", 0.55),
    ]):
        means = [summary["arms"][a][k]["mean"] for a in ARMS]
        cis = [summary["arms"][a][k]["ci95"] for a in ARMS]
        off = -w / 2 if idx == 0 else w / 2
        bars = ax.bar(x + off, means, width=w, yerr=cis, capsize=3,
                      color=[ARM_COLORS[a] for a in ARMS], alpha=alpha,
                      hatch=hatch, edgecolor="#222222", linewidth=0.7, label=lbl)
        for b, m, ci in zip(bars, means, cis):
            ax.text(b.get_x() + b.get_width() / 2, m + ci + 1.2, f"{m:.1f}", ha="center", va="bottom", fontsize=7.2)
    ax.axhline(25.0, color="#666666", linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylim(0, 96)
    ax.set_ylabel("4-Choice Accuracy (%)")
    ax.set_title("B. U1 Held-Out Nouns & Actions\n(as-trained)")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(frameon=True, fontsize=7.5, loc="lower right")

    # Panel C: U2 Compositional Sentences
    ax = axes[2]
    wc = 0.25
    for idx, (k, lbl, hatch, alpha) in enumerate([
        ("action_object_acc", "Action+Obj", "", 0.92),
        ("property_object_acc", "Property+Obj", "//", 0.65),
        ("negation_acc", "Negation", "..", 0.48),
    ]):
        means = [summary["arms"][a][k]["mean"] for a in ARMS]
        cis = [summary["arms"][a][k]["ci95"] for a in ARMS]
        off = (idx - 1) * wc
        ax.bar(x + off, means, width=wc, yerr=cis, capsize=2.5,
               color=[ARM_COLORS[a] for a in ARMS], alpha=alpha,
               hatch=hatch, edgecolor="#222222", linewidth=0.6, label=lbl)
    ax.axhline(25.0, color="#666666", linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylim(0, 96)
    ax.set_ylabel("4-Choice Accuracy (%)")
    ax.set_title("C. U2 Compositional Sentences (pooled)\n(as-trained)")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(frameon=True, fontsize=7.5, loc="lower right")

    n_seeds = summary["config"]["n_seeds"]
    fig.suptitle(
        f"Gaze-Mechanism Ablations — {backbone_label} (n=630, {n_seeds} seeds, 95% seed CIs)",
        fontsize=11.5,
        y=1.02,
    )
    fig.tight_layout()
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "u6_gaze_ablations.png", dpi=200, bbox_inches="tight")
    fig.savefig(fig_dir / "u6_gaze_ablations.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, required=True, help="Locked U3 or U5 runs root (supplies V and V+G)")
    parser.add_argument("--ablation-root", type=Path, required=True, help="Root containing V+G_gaussian_only, V+G_closeup_only, V+G_noisy_gaze")
    parser.add_argument("--emb-cache", type=Path, required=True, help="Cached dinov2_eval_cache.pt or babyview_eval_cache.pt")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--backbone-label", type=str, required=True)
    parser.add_argument("--generator-json", type=Path, default=Path("outputs/speech/child_gaze/generator.json"))
    parser.add_argument("--konkle-root", type=Path, default=Path("outputs/assets/konkle/raw/17-objects"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        summary = json.loads((args.out_dir / "u6_gaze_ablations_summary.json").read_text(encoding="utf-8"))
        plot_ablation_summary(summary, args.out_dir, args.backbone_label)
        return

    from nursery.learner import _upstream_module
    from nursery.unified.evaluate import STUDY, U2_FROZEN, load_checkpoint, step9_subset
    from nursery.unified.u2_data import training_rows
    from scripts.u6_devbench_transfer import (
        build_konkle_w2i_trials,
        score_konkle_both_directions,
    )

    gen = json.loads(args.generator_json.read_text(encoding="utf-8"))
    konkle_cats = sorted(gen["config"]["konkle"]["categories"])
    konkle_items: list[tuple[Path, str]] = []
    for cat in konkle_cats:
        cat_dir = args.konkle_root / cat
        imgs = sorted([p for p in cat_dir.iterdir() if not p.name.startswith("._") and p.suffix.lower() in (".jpg", ".jpeg", ".png")])
        for p in imgs[:5]:
            konkle_items.append((p, cat))

    rng = np.random.default_rng(0)
    konkle_choices = [[cat, *rng.choice([c for c in konkle_cats if c != cat], size=3, replace=False).tolist()] for _, cat in konkle_items]
    konkle_w2i_trials = build_konkle_w2i_trials(konkle_items, konkle_cats, seed=1)

    cached = torch.load(args.emb_cache, map_location="cpu", weights_only=True)
    konkle_embs = cached["konkle_embs"]

    protocol = json.loads((STUDY / "protocol.json").read_text(encoding="utf-8"))
    subset = step9_subset(protocol, 630)
    u2_rows = training_rows(U2_FROZEN, subset)
    vocab = _upstream_module("train").build_vocab(u2_rows.text, min_freq=1)

    seed_rows = []
    for arm in ARMS:
        root = args.baseline_root if arm in ("V", "V+G") else args.ablation_root
        cond = "V" if arm == "V" else "V+G"
        for seed in args.seeds:
            run_dir = root / arm / "n630" / f"seed{seed}"
            ckpt_path = run_dir / "best.pt"
            metrics_path = run_dir / "metrics.json"
            model, _ = load_checkpoint(ckpt_path, args.device)
            k_res = score_konkle_both_directions(
                model, cond, konkle_embs, konkle_choices, konkle_w2i_trials, vocab, args.device
            )
            m = json.loads(metrics_path.read_text(encoding="utf-8"))
            s_acc = m["summary"]["accuracy"]["as_trained"]
            comp = m["summary"]["compositional"]
            seed_rows.append({
                "arm": arm,
                "seed": seed,
                "best_epoch": m["summary"]["best_epoch"],
                "konkle_w2i_acc": k_res["konkle_w2i_acc"],
                "konkle_acc": k_res["konkle_acc"],
                "noun_acc": s_acc["noun"],
                "action_acc": s_acc["action"],
                "action_object_acc": comp["action_object"]["pooled"]["accuracy"],
                "property_object_acc": comp["property_object"]["pooled"]["accuracy"],
                "negation_acc": comp["negation"]["pooled"]["accuracy"],
                "action_object_test": comp["action_object"]["test"]["accuracy"],
                "property_object_test": comp["property_object"]["test"]["accuracy"],
                "negation_test": comp["negation"]["test"]["accuracy"],
            })

    csv_path = args.out_dir / "u6_gaze_ablations_seeds.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(seed_rows[0].keys()))
        writer.writeheader()
        writer.writerows(seed_rows)

    metric_keys = [
        "konkle_w2i_acc", "konkle_acc", "noun_acc", "action_acc",
        "action_object_acc", "property_object_acc", "negation_acc",
        "action_object_test", "property_object_test", "negation_test",
    ]
    n_seeds = len(args.seeds)
    t_crit = float(stats.t.ppf(0.975, df=n_seeds - 1)) if n_seeds >= 2 else 0.0
    summary = {
        "config": {
            "backbone_label": args.backbone_label,
            "n_clips": 630,
            "seeds": args.seeds,
            "n_seeds": n_seeds,
            "epochs": 60,
            "static_window": 2,
            "noisy_gaze_spec": "p_distractor=0.5 (same-partition donor swap of point+closeup) + jitter_std=0.15 clamped to [0,1] on gaze_point",
        },
        "arms": {},
    }
    for arm in ARMS:
        c_rows = [r for r in seed_rows if r["arm"] == arm]
        summary["arms"][arm] = {}
        for mk in metric_keys:
            vals = np.array([r[mk] for r in c_rows], dtype=float)
            sd = float(np.std(vals, ddof=1)) if n_seeds >= 2 else 0.0
            ci95 = float(t_crit * sd / np.sqrt(n_seeds)) if n_seeds >= 2 else 0.0
            summary["arms"][arm][mk] = {"mean": float(np.mean(vals)), "sd": sd, "ci95": ci95}

    (args.out_dir / "u6_gaze_ablations_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_ablation_summary(summary, args.out_dir, args.backbone_label)

    print(f"\n=== GAZE-MECHANISM ABLATIONS ({args.backbone_label}, n=630, {n_seeds} seeds) ===")
    for arm in ARMS:
        a = summary["arms"][arm]
        print(
            f"  {arm:18s} | K(1w->4i)={a['konkle_w2i_acc']['mean']:.1f}±{a['konkle_w2i_acc']['sd']:.1f}% | "
            f"K(1i->4w)={a['konkle_acc']['mean']:.1f}±{a['konkle_acc']['sd']:.1f}% | "
            f"N={a['noun_acc']['mean']:.1f} A={a['action_acc']['mean']:.1f} | "
            f"AO={a['action_object_acc']['mean']:.1f} PO={a['property_object_acc']['mean']:.1f} "
            f"Neg={a['negation_acc']['mean']:.1f}"
        )


if __name__ == "__main__":
    main()
