"""Step U6 Part 1: Wordbank AoA prediction, Aoapred regression, and vocabulary growth."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import io
import json
import urllib.request
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None
import numpy as np
import pandas as pd
from scipy import optimize, stats

CONDITIONS = ["V+G+B", "V+G", "V", "CLIP-Global", "BabyLLaVA-Nursery"]
CLIP_COUNTS = [63, 158, 315, 473, 630]
SEEDS = [0, 1, 2, 3, 4]

COLORS = {
    "V+G+B": "#1b9e77",
    "V+G": "#386cb0",
    "V": "#7570b3",
    "CLIP-Global": "#d95f02",
    "BabyLLaVA-Nursery": "#e7298a",
}
MARKERS = {
    "V+G+B": "o",
    "V+G": "s",
    "V": "^",
    "CLIP-Global": "D",
    "BabyLLaVA-Nursery": "v",
}

NOUN_ALIASES = {
    "socks": "sock",
    "leaves": "leaf",
    "phone": "telephone",
    "bike": "bicycle",
    "glasses": "eyeglasses",
}

VERB_ALIASES = {
    "drink": "drink (action)",
    "inspect": "look",
    "offhand": "hold",
}


def fetch_cached_text(url: str, cache_path: Path) -> str:
    """Fetch URL with local disk caching for offline-safe reruns."""
    if cache_path.exists():
        return cache_path.read_text(encoding="utf-8")
    req = urllib.request.Request(url, headers={"User-Agent": "nursery-u6-wordbank"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        text = resp.read().decode("utf-8")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(text, encoding="utf-8")
    return text


def fit_wordbank_aoa(
    ages: np.ndarray | list[float],
    props: np.ndarray | list[float],
    ns: np.ndarray | list[float],
    *,
    min_aoa: float = 8.0,
    max_aoa: float = 30.0,
) -> float | None:
    """Compute Wordbank 50% AoA via binomial-weighted logistic regression (-b0 / b1)."""
    ages = np.asarray(ages, dtype=float)
    props = np.asarray(props, dtype=float)
    ns = np.asarray(ns, dtype=float)
    if len(ages) < 3 or np.all(props <= 0.0) or np.all(props >= 1.0):
        return None
    props = np.clip(props, 1e-5, 1.0 - 1e-5)
    ns = np.maximum(ns, 1.0)
    k = props * ns

    # Center age for numerical stability
    age_mean = float(np.mean(ages))
    x = ages - age_mean

    def nll(params: np.ndarray) -> float:
        b0, b1 = params
        z = np.clip(b0 + b1 * x, -30.0, 30.0)
        # log(1 + exp(z)) = logaddexp(0, z)
        return float(np.sum(ns * np.logaddexp(0.0, z) - k * z))

    res = optimize.minimize(nll, x0=np.array([0.0, 0.25]), method="BFGS")
    b0, b1 = float(res.x[0]), float(res.x[1])
    if res.success and b1 > 0.02:
        aoa = age_mean - (b0 / b1)
        if min_aoa <= aoa <= max_aoa:
            return float(aoa)

    # Linear interpolation fallback if logistic fit is degenerate
    order = np.argsort(ages)
    ages_s, props_s = ages[order], props[order]
    for i in range(len(ages_s) - 1):
        if props_s[i] <= 0.5 <= props_s[i + 1] and props_s[i + 1] > props_s[i]:
            frac = (0.5 - props_s[i]) / (props_s[i + 1] - props_s[i])
            aoa = float(ages_s[i] + frac * (ages_s[i + 1] - ages_s[i]))
            if min_aoa <= aoa <= max_aoa:
                return aoa
    return None


def load_wordbank_norms(
    words: list[tuple[str, str]],
    cache_dir: Path,
) -> dict[str, dict[str, float | str | None]]:
    """Map (word, word_class) to English (American) CDI comprehension & production AoA."""
    idx_text = fetch_cached_text(
        "https://langcog.github.io/wordbank-datapage/slices/unilemmas/index.json",
        cache_dir / "index.json",
    )
    idx = json.loads(idx_text)
    by_exact: dict[str, list[dict]] = {}
    by_base: dict[str, list[dict]] = {}
    for item in idx:
        ul = item["uni_lemma"].lower()
        by_exact.setdefault(ul, []).append(item)
        base = ul.split(" (")[0].strip()
        by_base.setdefault(base, []).append(item)

    candidates: dict[str, list[dict]] = {}
    for word, wclass in words:
        if wclass == "noun":
            keys = [word]
            if word in NOUN_ALIASES:
                keys.append(NOUN_ALIASES[word])
        elif wclass == "verb":
            keys = [VERB_ALIASES[word]] if word in VERB_ALIASES else [word]
        elif wclass == "property":
            # Exclude 'light' since English CDI only has light (object), not light (description)
            keys = [word] if word == "heavy" else []
        else:
            keys = []

        matched = []
        for k in keys:
            if k in by_exact:
                matched.extend(by_exact[k])
            elif k in by_base:
                matched.extend(by_base[k])
        # Deduplicate by slug
        seen = {}
        for m in matched:
            seen[m["slug"]] = m
        candidates[word] = list(seen.values())

    unique_slugs = sorted({m["slug"] for ms in candidates.values() for m in ms})

    def _fetch_slug(slug: str) -> tuple[str, list[dict]]:
        url = f"https://langcog.github.io/wordbank-datapage/slices/unilemmas/{slug}.csv"
        txt = fetch_cached_text(url, cache_dir / f"{slug}.csv")
        rows = [
            r
            for r in csv.DictReader(io.StringIO(txt))
            if r.get("language") == "English (American)" and r.get("sex", "All") == "All"
        ]
        return slug, rows

    slug_rows: dict[str, list[dict]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        for slug, rows in pool.map(_fetch_slug, unique_slugs):
            slug_rows[slug] = rows

    out: dict[str, dict[str, float | str | None]] = {}
    for word, wclass in words:
        best_ul = None
        comp_aoa = None
        prod_aoa = None
        for m in candidates[word]:
            rows = slug_rows.get(m["slug"], [])
            if not rows:
                continue
            by_meas: dict[str, list[dict]] = {"understands": [], "produces": []}
            for r in rows:
                meas = r.get("measure", "")
                if meas in by_meas and r.get("age") and r.get("prop") and r.get("n"):
                    by_meas[meas].append(r)
            c_fit = (
                fit_wordbank_aoa(
                    [float(r["age"]) for r in by_meas["understands"]],
                    [float(r["prop"]) for r in by_meas["understands"]],
                    [float(r["n"]) for r in by_meas["understands"]],
                    min_aoa=8.0,
                    max_aoa=18.0,
                )
                if by_meas["understands"]
                else None
            )
            p_fit = (
                fit_wordbank_aoa(
                    [float(r["age"]) for r in by_meas["produces"]],
                    [float(r["prop"]) for r in by_meas["produces"]],
                    [float(r["n"]) for r in by_meas["produces"]],
                    min_aoa=14.0,
                    max_aoa=30.0,
                )
                if by_meas["produces"]
                else None
            )
            if c_fit is not None or p_fit is not None:
                best_ul = m["uni_lemma"]
                comp_aoa = c_fit
                prod_aoa = p_fit
                break
        out[word] = {
            "word": word,
            "word_class": wclass,
            "uni_lemma": best_ul,
            "aoa_understands": comp_aoa,
            "aoa_produces": prod_aoa,
        }
    return out


def interpolate_mastery(accs: list[float], threshold: float = 0.75) -> tuple[float, bool]:
    """Interpolate clip count where accuracy crosses threshold; right-censor smoothly if never."""
    for i, a in enumerate(accs):
        if a >= threshold:
            if i == 0:
                return float(CLIP_COUNTS[0]), True
            a0, a1 = accs[i - 1], a
            c0, c1 = CLIP_COUNTS[i - 1], CLIP_COUNTS[i]
            frac = (threshold - a0) / max(a1 - a0, 1e-8)
            return float(c0 + frac * (c1 - c0)), True
    # Right-censored: preserve ordering by final accuracy deficit below threshold
    return float(CLIP_COUNTS[-1] + (threshold - accs[-1]) * 1000.0), False


def extract_model_curves(runs_root: Path, prop_masses: list[str]) -> dict:
    """Load per-word accuracies across (condition, n_clips, seed) from metrics.json."""
    noun_acc: dict[str, dict[int, dict[int, dict[str, float]]]] = {}
    verb_acc: dict[str, dict[int, dict[int, dict[str, float]]]] = {}
    prop_acc: dict[str, dict[int, dict[int, dict[str, float]]]] = {}

    for cond in CONDITIONS:
        noun_acc[cond] = {}
        verb_acc[cond] = {}
        prop_acc[cond] = {}
        for n in CLIP_COUNTS:
            noun_acc[cond][n] = {}
            verb_acc[cond][n] = {}
            prop_acc[cond][n] = {}
            for s in SEEDS:
                p = runs_root / cond / f"n{n}" / f"seed{s}" / "metrics.json"
                with p.open("r", encoding="utf-8") as f:
                    m = json.load(f)

                # Nouns
                nt = m["held_out"]["as_trained"]["noun"]["test"]
                by_n: dict[str, list[float]] = {}
                for q, c in zip(nt["queries"], nt["credits"]):
                    by_n.setdefault(q, []).append(float(c))
                noun_acc[cond][n][s] = {w: float(np.mean(cs)) for w, cs in by_n.items()}

                # Verbs
                at = m["held_out"]["as_trained"]["action"]["test"]
                by_v: dict[str, list[float]] = {}
                for q, c in zip(at["queries"], at["credits"]):
                    by_v.setdefault(q, []).append(float(c))
                verb_acc[cond][n][s] = {w: float(np.mean(cs)) for w, cs in by_v.items()}

                # Properties (heavy/light) aligned with property_object.parquet
                po_trials = m["held_out"]["compositional"]["property_object"]["trials"]
                by_p: dict[str, list[float]] = {}
                for mass, tr in zip(prop_masses, po_trials):
                    by_p.setdefault(mass, []).append(float(tr["credit"]))
                prop_acc[cond][n][s] = {w: float(np.mean(cs)) for w, cs in by_p.items()}

    return {"noun": noun_acc, "verb": verb_acc, "property": prop_acc}


def bootstrap_corr(
    x: np.ndarray,
    y: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute Spearman rho and Pearson r with word-level bootstrap 95% CIs."""
    rho, rho_p = stats.spearmanr(x, y)
    r, r_p = stats.pearsonr(x, y)
    rng = np.random.default_rng(seed)
    rhos, rs = [], []
    n = len(x)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        xb, yb = x[idx], y[idx]
        if np.std(xb) > 1e-12 and np.std(yb) > 1e-12:
            rhos.append(stats.spearmanr(xb, yb).statistic)
            rs.append(stats.pearsonr(xb, yb).statistic)
    return {
        "spearman_rho": float(rho),
        "spearman_p": float(rho_p),
        "spearman_ci_lo": float(np.percentile(rhos, 2.5)),
        "spearman_ci_hi": float(np.percentile(rhos, 97.5)),
        "pearson_r": float(r),
        "pearson_p": float(r_p),
        "pearson_ci_lo": float(np.percentile(rs, 2.5)),
        "pearson_ci_hi": float(np.percentile(rs, 97.5)),
    }


def fit_ols(X: np.ndarray, y: np.ndarray) -> dict[str, object]:
    """Fit OLS with intercept and return R2, standardized betas, and t-test p-values."""
    n = len(y)
    # Standardize predictors & outcome for standardized betas; keep intercept for R2
    X_std = (X - X.mean(axis=0)) / np.maximum(X.std(axis=0), 1e-12)
    y_std = (y - y.mean()) / max(y.std(), 1e-12)
    X_des = np.column_stack([np.ones(n), X_std])
    beta, *_ = np.linalg.lstsq(X_des, y_std, rcond=None)
    y_hat = X_des @ beta
    resid = y_std - y_hat
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y_std - y_std.mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)

    df = n - X_des.shape[1]
    s2 = ss_res / max(df, 1)
    cov = s2 * np.linalg.pinv(X_des.T @ X_des)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-15))
    t_vals = beta / se
    p_vals = 2.0 * stats.t.sf(np.abs(t_vals), df=max(df, 1))
    return {
        "r2": float(r2),
        "betas": [float(b) for b in beta[1:]],
        "p_vals": [float(p) for p in p_vals[1:]],
        "n": int(n),
        "df": int(df),
    }


def plot_aoa_comparison(
    df_sub: pd.DataFrame,
    corr_summary: dict,
    backbone_label: str,
    out_dir: Path,
) -> None:
    """Create 2-panel Model Learnability vs Wordbank AoA figure."""
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.1), dpi=180)

    # Panel A: V+G+B vs V mean accuracy against Wordbank Production AoA (WS, n=49)
    ax = axes[0]
    sub = df_sub.dropna(subset=["aoa_produces"]).copy()
    x_aoa = sub["aoa_produces"].to_numpy()
    for cond in ["V+G+B", "V"]:
        y_acc = sub[f"{cond}_mean_acc"].to_numpy() * 100.0
        ax.scatter(
            x_aoa,
            y_acc,
            color=COLORS[cond],
            marker=MARKERS[cond],
            alpha=0.78,
            s=42,
            label=f"{cond} (ρ={corr_summary['produces'][cond]['mean_acc']['spearman_rho']:+.2f})",
        )
        slope, intercept = np.polyfit(x_aoa, y_acc, 1)
        xs = np.linspace(x_aoa.min(), x_aoa.max(), 50)
        ax.plot(xs, slope * xs + intercept, color=COLORS[cond], linewidth=2.0, alpha=0.9)

    for word, dx, dy in [
        ("ball", 4, -10),
        ("dog", 4, 4),
        ("shoe", 4, -10),
        ("cookie", 4, 4),
        ("hammer", -28, 5),
        ("scissors", -24, 5),
        ("basket", -26, -11),
    ]:
        row = sub[sub["word"] == word]
        if not row.empty:
            rx = float(row["aoa_produces"].iloc[0])
            ry = float(row["V+G+B_mean_acc"].iloc[0]) * 100.0
            ax.annotate(word, (rx, ry), xytext=(dx, dy), textcoords="offset points", fontsize=8, color="#222222")

    ax.set_xlabel("Human Wordbank Production AoA (WS, months)")
    ax.set_ylabel("Model Mean Accuracy Across 63–630 Clips (%)")
    ax.set_title(f"A. Word Learnability vs. Human Production AoA (n={len(sub)} nouns)")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(frameon=True, fontsize=9, loc="upper right")

    # Panel B: Spearman rho across all 5 architectures (Comprehension & Production)
    ax2 = axes[1]
    x_pos = np.arange(len(CONDITIONS))
    width = 0.36
    for idx, (meas, label, hatch) in enumerate(
        [("understands", "Comprehension AoA (WG, n=19)", ""), ("produces", "Production AoA (WS, n=49)", "//")]
    ):
        vals = [corr_summary[meas][c]["mastery"]["spearman_rho"] for c in CONDITIONS]
        lo = [max(0.0, v - corr_summary[meas][c]["mastery"]["spearman_ci_lo"]) for v, c in zip(vals, CONDITIONS)]
        hi = [max(0.0, corr_summary[meas][c]["mastery"]["spearman_ci_hi"] - v) for v, c in zip(vals, CONDITIONS)]
        offset = -width / 2 if idx == 0 else width / 2
        bars = ax2.bar(
            x_pos + offset,
            vals,
            width=width,
            yerr=[lo, hi],
            capsize=3,
            color=[COLORS[c] for c in CONDITIONS],
            alpha=0.92 if idx == 0 else 0.58,
            hatch=hatch,
            edgecolor="#222222",
            linewidth=0.7,
            label=label,
        )
        for bar, v, l_err, h_err in zip(bars, vals, lo, hi):
            y_txt = (v + h_err + 0.02) if v >= 0 else (v - l_err - 0.02)
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                y_txt,
                f"{v:+.2f}",
                ha="center",
                va="bottom" if v >= 0 else "top",
                fontsize=7.2,
            )

    ax2.axhline(0.0, color="#444444", linewidth=0.9)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(CONDITIONS, rotation=15, ha="right", fontsize=9)
    ax2.set_ylabel("Spearman ρ (Model Mastery Clips vs. Human AoA)")
    ax2.set_title(f"B. AoA Alignment ({backbone_label}; 95% word bootstrap CIs)")
    ax2.set_ylim(-0.72, 0.80)
    ax2.grid(axis="y", alpha=0.25, linestyle="--")
    ax2.legend(frameon=True, fontsize=8.5, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_dir / "figures" / "u6_wordbank_aoa_comparison.png", dpi=200)
    fig.savefig(out_dir / "figures" / "u6_wordbank_aoa_comparison.pdf")
    plt.close(fig)


def plot_vocab_growth(growth: dict, backbone_label: str, out_dir: Path) -> None:
    """Create 2-panel Vocabulary Growth & Acceleration figure."""
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.7), dpi=180)
    xs = np.array(CLIP_COUNTS, dtype=float)

    for ax, thresh_key, title in [
        (axes[0], "mastered_75", "A. Nouns Mastered (≥ 75% Accuracy, out of 76)"),
        (axes[1], "mastered_50", "B. Nouns Acquired (≥ 50% Accuracy, out of 76)"),
    ]:
        for cond in CONDITIONS:
            means = np.array([growth[cond][str(n)][thresh_key]["mean"] for n in CLIP_COUNTS])
            ci = np.array([growth[cond][str(n)][thresh_key]["ci95"] for n in CLIP_COUNTS])
            ax.plot(
                xs,
                means,
                color=COLORS[cond],
                marker=MARKERS[cond],
                linewidth=2.2,
                markersize=6,
                label=f"{cond} ({means[-1]:.1f} @ 630)",
            )
            ax.fill_between(xs, means - ci, means + ci, color=COLORS[cond], alpha=0.14)
        ax.set_xlabel("Training Experience (Clips)")
        ax.set_ylabel("Nouns Above Threshold (mean ± 95% seed CI)")
        ax.set_title(title)
        ax.set_xticks(CLIP_COUNTS)
        ax.set_ylim(0, 76)
        ax.grid(alpha=0.25, linestyle="--")
        ax.legend(frameon=True, fontsize=8.5, loc="upper left")

    fig.suptitle(f"Nursery Vocabulary Growth Curves — {backbone_label}", fontsize=12, y=1.01)
    fig.tight_layout()
    fig.savefig(out_dir / "figures" / "u6_vocabulary_growth_curve.png", dpi=200, bbox_inches="tight")
    fig.savefig(out_dir / "figures" / "u6_vocabulary_growth_curve.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, default=Path("outputs/runs/unified_u3_curves"))
    parser.add_argument("--manifest", type=Path, default=Path("outputs/runs/unified_u2_data/frozen/manifest.parquet"))
    parser.add_argument("--prop-parquet", type=Path, default=Path("outputs/runs/unified_u2_data/frozen/property_object.parquet"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/runs/unified_u6_wordbank"))
    parser.add_argument("--backbone-label", type=str, default="dinov2-base (U3)")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "figures").mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        res = json.loads((args.out_dir / "u6_wordbank_results.json").read_text(encoding="utf-8"))
        df_all = pd.read_csv(args.out_dir / "word_level_table.csv")
        nouns_only = df_all[df_all["word_class"] == "noun"].copy()
        plot_aoa_comparison(nouns_only, res["correlations"], res["backbone_label"], args.out_dir)
        plot_vocab_growth(res["vocabulary_growth"], res["backbone_label"], args.out_dir)
        return
    cache_dir = args.out_dir / "wordbank_cache"

    # Load property trial masses & train frequencies
    prop_df = pd.read_parquet(args.prop_parquet)
    prop_masses = prop_df["mass"].astype(str).tolist()
    man = pd.read_parquet(args.manifest)
    train_man = man[man["split"] == "train"]
    train_noun_counts = train_man["referent"].dropna().value_counts().to_dict()

    # Extract all model accuracies
    curves = extract_model_curves(args.runs_root, prop_masses)
    test_nouns = sorted(curves["noun"]["V+G+B"][630][0].keys())
    test_verbs = sorted(curves["verb"]["V+G+B"][630][0].keys())
    test_props = sorted(curves["property"]["V+G+B"][630][0].keys())

    # Fetch Wordbank English (American) CDI norms
    word_list = [(w, "noun") for w in test_nouns] + [(w, "verb") for w in test_verbs] + [(w, "property") for w in test_props]
    wb_norms = load_wordbank_norms(word_list, cache_dir)

    # Build word-level table across seed-averaged learning curves
    rows = []
    for word, wclass in word_list:
        row = dict(wb_norms[word])
        row["train_freq"] = int(train_noun_counts.get(word, 0)) if wclass == "noun" else 0
        row["log_train_freq"] = float(np.log1p(row["train_freq"]))
        row["word_len"] = len(word)
        for cond in CONDITIONS:
            # Mean across seeds at each clip count
            clip_means = [
                float(np.mean([curves[wclass][cond][n][s][word] for s in SEEDS]))
                for n in CLIP_COUNTS
            ]
            mastery_clips, ever_mastered = interpolate_mastery(clip_means, threshold=0.75)
            row[f"{cond}_acc_63"] = clip_means[0]
            row[f"{cond}_acc_315"] = clip_means[2]
            row[f"{cond}_acc_630"] = clip_means[-1]
            row[f"{cond}_mean_acc"] = float(np.mean(clip_means))
            row[f"{cond}_mastery_clips"] = mastery_clips
            row[f"{cond}_ever_mastered"] = ever_mastered
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(args.out_dir / "word_level_table.csv", index=False)

    nouns_df = df[df["word_class"] == "noun"].copy()
    matched_comp = nouns_df.dropna(subset=["aoa_understands"]).copy()
    matched_prod = nouns_df.dropna(subset=["aoa_produces"]).copy()

    # Correlations & Aoapred-style regressions
    corr_summary: dict = {"understands": {}, "produces": {}}
    aoapred_summary: dict = {"understands": {}, "produces": {}}

    for meas_key, sub_df in [("understands", matched_comp), ("produces", matched_prod)]:
        y = sub_df[f"aoa_{meas_key}"].to_numpy(dtype=float)
        X_base = sub_df[["log_train_freq", "word_len"]].to_numpy(dtype=float)
        base_fit = fit_ols(X_base, y)
        aoapred_summary[meas_key]["baseline_freq_len"] = base_fit

        for cond in CONDITIONS:
            x_mast = sub_df[f"{cond}_mastery_clips"].to_numpy(dtype=float)
            x_macc = sub_df[f"{cond}_mean_acc"].to_numpy(dtype=float)

            # Also compute seed-level distribution of Spearman rho
            seed_rhos_mast = []
            seed_rhos_macc = []
            for s in SEEDS:
                s_macc = []
                s_mast = []
                for w in sub_df["word"]:
                    c_accs = [curves["noun"][cond][n][s][w] for n in CLIP_COUNTS]
                    s_macc.append(float(np.mean(c_accs)))
                    s_mast.append(interpolate_mastery(c_accs, 0.75)[0])
                seed_rhos_mast.append(float(stats.spearmanr(s_mast, y).statistic))
                seed_rhos_macc.append(float(stats.spearmanr(s_macc, y).statistic))

            c_mast = bootstrap_corr(x_mast, y)
            c_mast["seed_mean_rho"] = float(np.mean(seed_rhos_mast))
            c_mast["seed_sd_rho"] = float(np.std(seed_rhos_mast, ddof=1))

            c_macc = bootstrap_corr(x_macc, y)
            c_macc["seed_mean_rho"] = float(np.mean(seed_rhos_macc))
            c_macc["seed_sd_rho"] = float(np.std(seed_rhos_macc, ddof=1))

            corr_summary[meas_key][cond] = {"mastery": c_mast, "mean_acc": c_macc}

            # Aoapred regression: add -mean_acc (so positive beta = harder/later in model -> later in human)
            X_aug = np.column_stack([X_base, -x_macc])
            aug_fit = fit_ols(X_aug, y)
            aug_fit["delta_r2"] = float(aug_fit["r2"] - base_fit["r2"])
            aoapred_summary[meas_key][cond] = aug_fit

    # Vocabulary growth curves (across all 76 nouns, per seed)
    growth: dict = {}
    for cond in CONDITIONS:
        growth[cond] = {}
        for n in CLIP_COUNTS:
            m75 = [sum(1 for w in test_nouns if curves["noun"][cond][n][s][w] >= 0.75) for s in SEEDS]
            m50 = [sum(1 for w in test_nouns if curves["noun"][cond][n][s][w] >= 0.50) for s in SEEDS]
            t_crit = float(stats.t.ppf(0.975, df=len(SEEDS) - 1))
            growth[cond][str(n)] = {
                "mastered_75": {
                    "mean": float(np.mean(m75)),
                    "sd": float(np.std(m75, ddof=1)),
                    "ci95": float(t_crit * np.std(m75, ddof=1) / np.sqrt(len(SEEDS))),
                },
                "mastered_50": {
                    "mean": float(np.mean(m50)),
                    "sd": float(np.std(m50, ddof=1)),
                    "ci95": float(t_crit * np.std(m50, ddof=1) / np.sqrt(len(SEEDS))),
                },
            }
        # Early vs late slope (words per 100 clips)
        early = (growth[cond]["315"]["mastered_75"]["mean"] - growth[cond]["63"]["mastered_75"]["mean"]) / 2.52
        late = (growth[cond]["630"]["mastered_75"]["mean"] - growth[cond]["315"]["mastered_75"]["mean"]) / 3.15
        growth[cond]["early_slope_per_100clips"] = float(early)
        growth[cond]["late_slope_per_100clips"] = float(late)

    # Descriptive verbs & properties
    non_noun_rows = df[df["word_class"] != "noun"][
        ["word", "word_class", "uni_lemma", "aoa_understands", "aoa_produces"]
        + [f"{c}_mean_acc" for c in CONDITIONS]
    ].to_dict(orient="records")

    coverage = {
        "total_test_nouns": len(test_nouns),
        "wordbank_understands_nouns": int(len(matched_comp)),
        "wordbank_produces_nouns": int(len(matched_prod)),
        "total_test_verbs": len(test_verbs),
        "wordbank_verbs": int(df[(df["word_class"] == "verb") & df["aoa_produces"].notna()].shape[0]),
        "total_test_properties": len(test_props),
        "wordbank_properties": int(df[(df["word_class"] == "property") & df["aoa_produces"].notna()].shape[0]),
        "excluded_property_note": "light excluded because English CDI only encodes light (object), not light (description)",
    }

    results = {
        "backbone_label": args.backbone_label,
        "coverage": coverage,
        "correlations": corr_summary,
        "aoapred_regression": aoapred_summary,
        "vocabulary_growth": growth,
        "descriptive_verbs_and_properties": non_noun_rows,
    }
    (args.out_dir / "u6_wordbank_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )

    if plt is not None:
        plot_aoa_comparison(nouns_df, corr_summary, args.backbone_label, args.out_dir)
        plot_vocab_growth(growth, args.backbone_label, args.out_dir)

    print("=== COVERAGE ===", json.dumps(coverage, indent=2))
    print("\n=== CORRELATIONS (Comprehension AoA) ===")
    for c in CONDITIONS:
        cm = corr_summary["understands"][c]["mastery"]
        ca = corr_summary["understands"][c]["mean_acc"]
        print(
            f"  {c:18s} | mastery rho={cm['spearman_rho']:+.3f} [{cm['spearman_ci_lo']:+.3f}, {cm['spearman_ci_hi']:+.3f}] (p={cm['spearman_p']:.3g}) | mean_acc rho={ca['spearman_rho']:+.3f}"
        )
    print("\n=== CORRELATIONS (Production AoA) ===")
    for c in CONDITIONS:
        cm = corr_summary["produces"][c]["mastery"]
        ca = corr_summary["produces"][c]["mean_acc"]
        print(
            f"  {c:18s} | mastery rho={cm['spearman_rho']:+.3f} [{cm['spearman_ci_lo']:+.3f}, {cm['spearman_ci_hi']:+.3f}] (p={cm['spearman_p']:.3g}) | mean_acc rho={ca['spearman_rho']:+.3f}"
        )
    print("\n=== AOAPRED REGRESSION (Human_AoA ~ log_train_freq + word_len + model_difficulty) ===")
    for meas in ["understands", "produces"]:
        b = aoapred_summary[meas]["baseline_freq_len"]
        print(f"  [{meas}] baseline R2={b['r2']:.4f} (n={b['n']})")
        for c in CONDITIONS:
            f = aoapred_summary[meas][c]
            print(f"    +{c:18s} R2={f['r2']:.4f} (ΔR2={f['delta_r2']:+.4f}, β_model={f['betas'][2]:+.3f}, p={f['p_vals'][2]:.3g})")
    print("\n=== VOCAB GROWTH (Nouns >= 75%) ===")
    for c in CONDITIONS:
        vals = [f"{growth[c][str(n)]['mastered_75']['mean']:.1f}" for n in CLIP_COUNTS]
        print(f"  {c:18s}: {' -> '.join(vals)} | early_slope={growth[c]['early_slope_per_100clips']:.2f}/100, late_slope={growth[c]['late_slope_per_100clips']:.2f}/100")


if __name__ == "__main__":
    main()
