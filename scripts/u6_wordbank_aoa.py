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


def normalized_auc(accs: list[float] | np.ndarray, clip_counts: list[int] | np.ndarray = CLIP_COUNTS) -> float:
    """Normalized trapezoidal AUC across unevenly spaced clip counts."""
    x = np.asarray(clip_counts, dtype=float)
    y = np.asarray(accs, dtype=float)
    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(trapz(y, x) / (x[-1] - x[0]))


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> dict[str, float]:
    """Partial Spearman correlation between x and y controlling for covariate z (rank-residualized)."""
    n = len(x)
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    rz = stats.rankdata(z)
    X_z = np.column_stack([np.ones(n), rz])
    res_x = rx - X_z @ np.linalg.lstsq(X_z, rx, rcond=None)[0]
    res_y = ry - X_z @ np.linalg.lstsq(X_z, ry, rcond=None)[0]
    if np.std(res_x) <= 1e-12 or np.std(res_y) <= 1e-12:
        return {"partial_rho": float("nan"), "p": float("nan"), "df": int(max(n - 3, 0))}
    r = float(np.corrcoef(res_x, res_y)[0, 1])
    r = float(np.clip(r, -1.0, 1.0))
    df = max(n - 3, 1)
    if abs(r) >= 1.0 - 1e-12:
        p = 0.0
    else:
        t_stat = r * np.sqrt(df / (1.0 - r * r))
        p = float(2.0 * stats.t.sf(abs(t_stat), df=df))
    return {"partial_rho": r, "p": p, "df": int(df)}


def fisher_mde_r(n: int, alpha: float = 0.05, power: float = 0.80) -> float | None:
    """Two-sided minimum detectable |r| via Fisher-z approximation."""
    if n <= 3:
        return None
    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z_beta = float(stats.norm.ppf(power))
    return float(np.tanh((z_alpha + z_beta) / np.sqrt(n - 3)))


def fit_ols(X: np.ndarray, y: np.ndarray) -> dict[str, object]:
    """Fit OLS with intercept and return R2, adj_R2, standardized betas, 95% CIs, and p-values."""
    n = len(y)
    k = X.shape[1]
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
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / max(df, 1)
    s2 = ss_res / max(df, 1)
    cov = s2 * np.linalg.pinv(X_des.T @ X_des)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-15))
    t_vals = beta / se
    p_vals = 2.0 * stats.t.sf(np.abs(t_vals), df=max(df, 1))
    t_crit = float(stats.t.ppf(0.975, df=max(df, 1)))
    ci_lo = beta - t_crit * se
    ci_hi = beta + t_crit * se
    return {
        "r2": float(r2),
        "adj_r2": float(adj_r2),
        "betas": [float(b) for b in beta[1:]],
        "beta_ci95_lo": [float(v) for v in ci_lo[1:]],
        "beta_ci95_hi": [float(v) for v in ci_hi[1:]],
        "p_vals": [float(p) for p in p_vals[1:]],
        "n": int(n),
        "k_predictors": int(k),
        "df": int(df),
    }


def summarize_censoring(
    words: list[str],
    curves_noun: dict,
    cond: str,
) -> dict[str, object]:
    """Count threshold-crossing and right-censored words (seed-mean curve and per-seed)."""
    n_total = len(words)
    crossed_75 = 0
    crossed_50 = 0
    for w in words:
        clip_means = [float(np.mean([curves_noun[cond][n][s][w] for s in SEEDS])) for n in CLIP_COUNTS]
        if interpolate_mastery(clip_means, threshold=0.75)[1]:
            crossed_75 += 1
        if interpolate_mastery(clip_means, threshold=0.50)[1]:
            crossed_50 += 1
    seed_crossed_75 = [
        sum(1 for w in words if interpolate_mastery([curves_noun[cond][n][s][w] for n in CLIP_COUNTS], 0.75)[1])
        for s in SEEDS
    ]
    seed_at_630_75 = [
        sum(1 for w in words if curves_noun[cond][CLIP_COUNTS[-1]][s][w] >= 0.75)
        for s in SEEDS
    ]
    n_censored_75 = n_total - crossed_75
    return {
        "n_total": int(n_total),
        "n_crossed_75": int(crossed_75),
        "n_right_censored_75": int(n_censored_75),
        "pct_right_censored_75": float(100.0 * n_censored_75 / max(n_total, 1)),
        "n_crossed_50": int(crossed_50),
        "n_right_censored_50": int(n_total - crossed_50),
        "seed_ever_crossed_75_mean": float(np.mean(seed_crossed_75)),
        "seed_ever_crossed_75_sd": float(np.std(seed_crossed_75, ddof=1)),
        "seed_at_630_75_mean": float(np.mean(seed_at_630_75)),
        "seed_at_630_75_sd": float(np.std(seed_at_630_75, ddof=1)),
        "warning_heavy_censoring": bool(crossed_75 < max(5, 0.25 * n_total)),
    }


def plot_aoa_comparison(
    df_sub: pd.DataFrame,
    corr_summary: dict,
    backbone_label: str,
    out_dir: Path,
    censoring: dict | None = None,
    power_limits: dict | None = None,
) -> None:
    """Create 2-panel Model Learnability (continuous AUC/accuracy) vs Wordbank AoA figure."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=180)

    # Panel A: V+G+B vs V continuous AUC against Wordbank Production AoA (WS, n=49)
    metric_key = "auc_norm" if "V+G+B_auc_norm" in df_sub.columns and "auc_norm" in corr_summary["produces"]["V+G+B"] else "mean_acc"
    metric_label = "Normalized AUC (63–630 Clips, %)" if metric_key == "auc_norm" else "Mean Accuracy (63–630 Clips, %)"
    ax = axes[0]
    sub = df_sub.dropna(subset=["aoa_produces"]).copy()
    x_aoa = sub["aoa_produces"].to_numpy()
    for cond in ["V+G+B", "V"]:
        y_acc = sub[f"{cond}_{metric_key}"].to_numpy() * 100.0
        rho_val = corr_summary["produces"][cond][metric_key]["spearman_rho"]
        ax.scatter(
            x_aoa,
            y_acc,
            color=COLORS[cond],
            marker=MARKERS[cond],
            alpha=0.78,
            s=42,
            label=f"{cond} (ρ={rho_val:+.2f})",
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
            ry = float(row[f"V+G+B_{metric_key}"].iloc[0]) * 100.0
            ax.annotate(word, (rx, ry), xytext=(dx, dy), textcoords="offset points", fontsize=8, color="#222222")

    ax.set_xlabel("Human Wordbank Production AoA (WS, months)")
    ax.set_ylabel(f"Model {metric_label}")
    mde_ws = f", MDE₈₀%≈{power_limits['produces']['mde_r_alpha05_power80']:.2f}" if power_limits else ""
    ax.set_title(f"A. Continuous Learnability vs. Production AoA (n={len(sub)}{mde_ws})")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(frameon=True, fontsize=9, loc="upper right")

    # Panel B: Spearman rho (difficulty = -continuous metric) across all 5 architectures
    ax2 = axes[1]
    x_pos = np.arange(len(CONDITIONS))
    width = 0.36
    mde_wg_txt = f", MDE₈₀%≈{power_limits['understands']['mde_r_alpha05_power80']:.2f}" if power_limits else ""
    for idx, (meas, label, hatch) in enumerate(
        [
            ("understands", f"WG Comprehension (n={len(df_sub.dropna(subset=['aoa_understands']))}{mde_wg_txt})", ""),
            ("produces", f"WS Production (n={len(sub)}{mde_ws})", "//"),
        ]
    ):
        # Flip sign so positive rho = harder/later in model corresponds to later human AoA
        vals = [-corr_summary[meas][c][metric_key]["spearman_rho"] for c in CONDITIONS]
        lo = [max(0.0, v - (-corr_summary[meas][c][metric_key]["spearman_ci_hi"])) for v, c in zip(vals, CONDITIONS)]
        hi = [max(0.0, (-corr_summary[meas][c][metric_key]["spearman_ci_lo"]) - v) for v, c in zip(vals, CONDITIONS)]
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
    ax2.set_ylabel(f"Spearman ρ (-{metric_key} vs. Human AoA)")
    cens_note = ""
    if censoring:
        wg_range = [censoring["understands"][c]["n_crossed_75"] for c in CONDITIONS]
        cens_note = f"; 75% uncensored WG={min(wg_range)}–{max(wg_range)}/19"
    ax2.set_title(f"B. Continuous AoA Alignment ({backbone_label}{cens_note})")
    ax2.set_ylim(-0.78, 0.85)
    ax2.grid(axis="y", alpha=0.25, linestyle="--")
    ax2.legend(frameon=True, fontsize=8.0, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_dir / "figures" / "u6_wordbank_aoa_comparison.png", dpi=200)
    fig.savefig(out_dir / "figures" / "u6_wordbank_aoa_comparison.pdf")
    plt.close(fig)


def plot_vocab_growth(growth: dict, backbone_label: str, out_dir: Path) -> None:
    """Create 3-panel Vocabulary Growth figure (threshold counts + continuous mean accuracy)."""
    has_cont = "mean_noun_acc_pct" in growth[CONDITIONS[0]][str(CLIP_COUNTS[0])]
    ncols = 3 if has_cont else 2
    fig, axes = plt.subplots(1, ncols, figsize=(5.6 * ncols, 4.7), dpi=180)
    xs = np.array(CLIP_COUNTS, dtype=float)

    panels = [
        (axes[0], "mastered_75", "A. Nouns ≥ 75% (of 76)\n[Threshold-crossing; S-curve sensitive]", (0, 76), "Nouns Above Threshold (mean ± 95% seed CI)"),
        (axes[1], "mastered_50", "B. Nouns ≥ 50% (of 76)\n[Threshold-crossing; S-curve sensitive]", (0, 76), "Nouns Above Threshold (mean ± 95% seed CI)"),
    ]
    if has_cont:
        panels.append(
            (axes[2], "mean_noun_acc_pct", "C. Mean Noun Accuracy (of 76)\n[Continuous, threshold-free]", (0, 100), "Mean Noun Accuracy (%) ± 95% seed CI")
        )

    for ax, thresh_key, title, ylim, ylabel in panels:
        for cond in CONDITIONS:
            means = np.array([growth[cond][str(n)][thresh_key]["mean"] for n in CLIP_COUNTS])
            ci = np.array([growth[cond][str(n)][thresh_key]["ci95"] for n in CLIP_COUNTS])
            unit = "%" if thresh_key == "mean_noun_acc_pct" else ""
            ax.plot(
                xs,
                means,
                color=COLORS[cond],
                marker=MARKERS[cond],
                linewidth=2.2,
                markersize=6,
                label=f"{cond} ({means[-1]:.1f}{unit} @ 630)",
            )
            ax.fill_between(xs, means - ci, means + ci, color=COLORS[cond], alpha=0.14)
        ax.set_xlabel("Training Experience (Clips)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xticks(CLIP_COUNTS)
        ax.set_ylim(*ylim)
        ax.grid(alpha=0.25, linestyle="--")
        ax.legend(frameon=True, fontsize=8.0, loc="upper left")

    fig.suptitle(f"Nursery Vocabulary Growth Curves — {backbone_label}", fontsize=12, y=1.02)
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
        plot_aoa_comparison(
            nouns_only,
            res["correlations"],
            res["backbone_label"],
            args.out_dir,
            censoring=res.get("censoring"),
            power_limits=res.get("power_limits"),
        )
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
            row[f"{cond}_acc_158"] = clip_means[1]
            row[f"{cond}_acc_315"] = clip_means[2]
            row[f"{cond}_acc_473"] = clip_means[3]
            row[f"{cond}_acc_630"] = clip_means[-1]
            row[f"{cond}_mean_acc"] = float(np.mean(clip_means))
            row[f"{cond}_auc_norm"] = normalized_auc(clip_means, CLIP_COUNTS)
            row[f"{cond}_mastery_clips"] = mastery_clips
            row[f"{cond}_ever_mastered"] = ever_mastered
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(args.out_dir / "word_level_table.csv", index=False)

    nouns_df = df[df["word_class"] == "noun"].copy()
    matched_comp = nouns_df.dropna(subset=["aoa_understands"]).copy()
    matched_prod = nouns_df.dropna(subset=["aoa_produces"]).copy()

    # Right-censoring audit across all 76 nouns, WG comprehension (n=19), and WS production (n=49)
    wg_words = matched_comp["word"].tolist()
    ws_words = matched_prod["word"].tolist()
    censoring = {
        "all_test_nouns": {c: summarize_censoring(test_nouns, curves["noun"], c) for c in CONDITIONS},
        "understands": {c: summarize_censoring(wg_words, curves["noun"], c) for c in CONDITIONS},
        "produces": {c: summarize_censoring(ws_words, curves["noun"], c) for c in CONDITIONS},
        "note": (
            "Right-censored words never reach 75% accuracy on the seed-mean curve by 630 clips. "
            "Their legacy mastery_clips value equals 630 + (0.75 - acc_630) * 1000, which is a linear "
            "rescaling of final accuracy deficit rather than an empirical mastery clip count."
        ),
    }

    # Power & sample-size limits (two-sided Fisher-z, alpha=0.05, power=0.80)
    power_limits = {
        "understands": {
            "n_nouns": int(len(matched_comp)),
            "ols_3pred_df": int(len(matched_comp) - 4),
            "mde_r_alpha05_power80": fisher_mde_r(len(matched_comp)),
        },
        "produces": {
            "n_nouns": int(len(matched_prod)),
            "ols_3pred_df": int(len(matched_prod) - 4),
            "mde_r_alpha05_power80": fisher_mde_r(len(matched_prod)),
        },
        "note": (
            "Small Wordbank overlap (WG n=19, WS n=49) severely limits statistical power: "
            "only large correlations (|r| >= MDE_80%) reach 80% power at two-sided alpha=0.05."
        ),
    }

    # Correlations, partial Spearman (controlling log_train_freq), & Aoapred-style regressions
    corr_summary: dict = {"understands": {}, "produces": {}}
    partial_freq_summary: dict = {"understands": {}, "produces": {}}
    aoapred_summary: dict = {"understands": {}, "produces": {}}

    for meas_key, sub_df in [("understands", matched_comp), ("produces", matched_prod)]:
        y = sub_df[f"aoa_{meas_key}"].to_numpy(dtype=float)
        log_freq = sub_df["log_train_freq"].to_numpy(dtype=float)
        X_freq = sub_df[["log_train_freq"]].to_numpy(dtype=float)
        X_base = sub_df[["log_train_freq", "word_len"]].to_numpy(dtype=float)
        base_freq_fit = fit_ols(X_freq, y)
        base_fit = fit_ols(X_base, y)
        aoapred_summary[meas_key]["baseline_freq_only"] = base_freq_fit
        aoapred_summary[meas_key]["baseline_freq_len"] = base_fit

        for cond in CONDITIONS:
            x_mast = sub_df[f"{cond}_mastery_clips"].to_numpy(dtype=float)
            x_macc = sub_df[f"{cond}_mean_acc"].to_numpy(dtype=float)
            x_auc = sub_df[f"{cond}_auc_norm"].to_numpy(dtype=float)
            x_630 = sub_df[f"{cond}_acc_630"].to_numpy(dtype=float)

            # Seed-level distributions of Spearman rho across all 4 metrics
            seed_rhos = {k: [] for k in ("mastery", "mean_acc", "auc_norm", "acc_630")}
            for s in SEEDS:
                s_macc, s_auc, s_630, s_mast = [], [], [], []
                for w in sub_df["word"]:
                    c_accs = [curves["noun"][cond][n][s][w] for n in CLIP_COUNTS]
                    s_macc.append(float(np.mean(c_accs)))
                    s_auc.append(normalized_auc(c_accs, CLIP_COUNTS))
                    s_630.append(float(c_accs[-1]))
                    s_mast.append(interpolate_mastery(c_accs, 0.75)[0])
                for key, vals in (("mastery", s_mast), ("mean_acc", s_macc), ("auc_norm", s_auc), ("acc_630", s_630)):
                    seed_rhos[key].append(float(stats.spearmanr(vals, y).statistic))

            corr_summary[meas_key][cond] = {}
            for key, arr in (("mastery", x_mast), ("mean_acc", x_macc), ("auc_norm", x_auc), ("acc_630", x_630)):
                c_res = bootstrap_corr(arr, y)
                c_res["seed_mean_rho"] = float(np.mean(seed_rhos[key]))
                c_res["seed_sd_rho"] = float(np.std(seed_rhos[key], ddof=1))
                if key == "mastery":
                    c_res["n_right_censored_75"] = censoring[meas_key][cond]["n_right_censored_75"]
                    c_res["n_crossed_75"] = censoring[meas_key][cond]["n_crossed_75"]
                corr_summary[meas_key][cond][key] = c_res

            # Partial Spearman controlling for log_train_freq (positive = harder/later model -> later human AoA)
            partial_freq_summary[meas_key][cond] = {
                "mean_acc_difficulty": partial_spearman(-x_macc, y, log_freq),
                "auc_norm_difficulty": partial_spearman(-x_auc, y, log_freq),
                "acc_630_difficulty": partial_spearman(-x_630, y, log_freq),
                "mastery_clips_censored": partial_spearman(x_mast, y, log_freq),
            }

            # Aoapred regression: Human_AoA ~ log_train_freq + word_len + model_difficulty
            # Legacy top-level keys remain -mean_acc; continuous alternatives stored under "by_metric".
            by_metric = {}
            for key, diff_vec in (
                ("mean_acc", -x_macc),
                ("auc_norm", -x_auc),
                ("acc_630", -x_630),
                ("mastery_clips", x_mast),
            ):
                X_aug = np.column_stack([X_base, diff_vec])
                aug = fit_ols(X_aug, y)
                aug["delta_r2"] = float(aug["r2"] - base_fit["r2"])
                aug["delta_r2_vs_freq_only"] = float(fit_ols(np.column_stack([X_freq, diff_vec]), y)["r2"] - base_freq_fit["r2"])
                aug["freq_only_plus_model"] = fit_ols(np.column_stack([X_freq, diff_vec]), y)
                by_metric[key] = aug
            legacy_fit = dict(by_metric["mean_acc"])
            legacy_fit["by_metric"] = by_metric
            aoapred_summary[meas_key][cond] = legacy_fit

    # Vocabulary growth curves (threshold counts + continuous mean noun accuracy, across all 76 nouns)
    growth: dict = {}
    t_crit = float(stats.t.ppf(0.975, df=len(SEEDS) - 1))
    for cond in CONDITIONS:
        growth[cond] = {}
        for n in CLIP_COUNTS:
            m75 = [sum(1 for w in test_nouns if curves["noun"][cond][n][s][w] >= 0.75) for s in SEEDS]
            m50 = [sum(1 for w in test_nouns if curves["noun"][cond][n][s][w] >= 0.50) for s in SEEDS]
            mean_pct = [100.0 * float(np.mean([curves["noun"][cond][n][s][w] for w in test_nouns])) for s in SEEDS]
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
                "mean_noun_acc_pct": {
                    "mean": float(np.mean(mean_pct)),
                    "sd": float(np.std(mean_pct, ddof=1)),
                    "ci95": float(t_crit * np.std(mean_pct, ddof=1) / np.sqrt(len(SEEDS))),
                },
            }
        # Threshold-count slopes (words per 100 clips) — S-curve threshold-crossing sensitive!
        early = (growth[cond]["315"]["mastered_75"]["mean"] - growth[cond]["63"]["mastered_75"]["mean"]) / 2.52
        late = (growth[cond]["630"]["mastered_75"]["mean"] - growth[cond]["315"]["mastered_75"]["mean"]) / 3.15
        # Continuous mean-accuracy slopes (percentage points per 100 clips) — threshold-free!
        cont_early = (growth[cond]["315"]["mean_noun_acc_pct"]["mean"] - growth[cond]["63"]["mean_noun_acc_pct"]["mean"]) / 2.52
        cont_late = (growth[cond]["630"]["mean_noun_acc_pct"]["mean"] - growth[cond]["315"]["mean_noun_acc_pct"]["mean"]) / 3.15
        growth[cond]["early_slope_per_100clips"] = float(early)
        growth[cond]["late_slope_per_100clips"] = float(late)
        growth[cond]["threshold_75_accel_ratio"] = float(late / early) if early > 1e-9 else None
        growth[cond]["mean_acc_slope_early_pp_per_100clips"] = float(cont_early)
        growth[cond]["mean_acc_slope_late_pp_per_100clips"] = float(cont_late)
        growth[cond]["mean_acc_accel_ratio"] = float(cont_late / cont_early) if cont_early > 1e-9 else None
        growth[cond]["threshold_spurt_artifact_flag"] = bool(late > early and cont_late <= cont_early)
        growth[cond]["slope_interpretation_note"] = (
            "Threshold-crossing counts (mastered_75) can show late/early slope jumps even when underlying "
            "continuous accuracy (mean_noun_acc_pct) is smooth or decelerating (concave S-curve crossing a fixed "
            "75% cutoff). Always compare threshold_75 slopes against threshold-free mean_acc slopes before "
            "claiming accelerating evidence accumulation."
        )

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
        "censoring": censoring,
        "power_limits": power_limits,
        "correlations": corr_summary,
        "partial_spearman_controlling_freq": partial_freq_summary,
        "aoapred_regression": aoapred_summary,
        "vocabulary_growth": growth,
        "descriptive_verbs_and_properties": non_noun_rows,
    }
    (args.out_dir / "u6_wordbank_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )

    if plt is not None:
        plot_aoa_comparison(
            nouns_df,
            corr_summary,
            args.backbone_label,
            args.out_dir,
            censoring=censoring,
            power_limits=power_limits,
        )
        plot_vocab_growth(growth, args.backbone_label, args.out_dir)

    print("=== COVERAGE ===", json.dumps(coverage, indent=2))
    print("\n=== POWER LIMITS (two-sided alpha=0.05, power=0.80) ===", json.dumps(power_limits, indent=2))
    print("\n=== RIGHT-CENSORING AUDIT (seed-mean curve >= 75% by 630 clips) ===")
    for scope in ["all_test_nouns", "understands", "produces"]:
        print(f"  [{scope}]")
        for c in CONDITIONS:
            cs = censoring[scope][c]
            print(
                f"    {c:18s}: {cs['n_crossed_75']:2d}/{cs['n_total']} crossed "
                f"({cs['n_right_censored_75']:2d} right-censored, {cs['pct_right_censored_75']:.1f}%) | "
                f"seed@630={cs['seed_at_630_75_mean']:.1f}±{cs['seed_at_630_75_sd']:.1f}"
            )
    print("\n=== CORRELATIONS (Comprehension AoA, WG n=" + str(len(matched_comp)) + ") ===")
    for c in CONDITIONS:
        cm = corr_summary["understands"][c]["mastery"]
        ca = corr_summary["understands"][c]["auc_norm"]
        c6 = corr_summary["understands"][c]["acc_630"]
        pf = partial_freq_summary["understands"][c]["auc_norm_difficulty"]
        print(
            f"  {c:18s} | mastery(cens) ρ={cm['spearman_rho']:+.3f} (cens={cm['n_right_censored_75']}/{len(matched_comp)}) | "
            f"auc_norm ρ={ca['spearman_rho']:+.3f} [{ca['spearman_ci_lo']:+.3f}, {ca['spearman_ci_hi']:+.3f}] (p={ca['spearman_p']:.3g}) | "
            f"acc630 ρ={c6['spearman_rho']:+.3f} | partial(-auc|freq) ρ={pf['partial_rho']:+.3f} (p={pf['p']:.3g})"
        )
    print("\n=== CORRELATIONS (Production AoA, WS n=" + str(len(matched_prod)) + ") ===")
    for c in CONDITIONS:
        cm = corr_summary["produces"][c]["mastery"]
        ca = corr_summary["produces"][c]["auc_norm"]
        c6 = corr_summary["produces"][c]["acc_630"]
        pf = partial_freq_summary["produces"][c]["auc_norm_difficulty"]
        print(
            f"  {c:18s} | mastery(cens) ρ={cm['spearman_rho']:+.3f} (cens={cm['n_right_censored_75']}/{len(matched_prod)}) | "
            f"auc_norm ρ={ca['spearman_rho']:+.3f} [{ca['spearman_ci_lo']:+.3f}, {ca['spearman_ci_hi']:+.3f}] (p={ca['spearman_p']:.3g}) | "
            f"acc630 ρ={c6['spearman_rho']:+.3f} | partial(-auc|freq) ρ={pf['partial_rho']:+.3f} (p={pf['p']:.3g})"
        )
    print("\n=== AOAPRED REGRESSION (Human_AoA ~ log_train_freq + word_len + -auc_norm) ===")
    for meas in ["understands", "produces"]:
        b = aoapred_summary[meas]["baseline_freq_len"]
        print(f"  [{meas}] baseline_freq_len R2={b['r2']:.4f} adjR2={b['adj_r2']:.4f} (n={b['n']}, df={b['df']})")
        for c in CONDITIONS:
            f = aoapred_summary[meas][c]["by_metric"]["auc_norm"]
            print(
                f"    +{c:18s} R2={f['r2']:.4f} (ΔR2={f['delta_r2']:+.4f}, "
                f"β_model={f['betas'][2]:+.3f} [{f['beta_ci95_lo'][2]:+.3f}, {f['beta_ci95_hi'][2]:+.3f}], p={f['p_vals'][2]:.3g})"
            )
    print("\n=== VOCAB GROWTH: Threshold >=75% vs Continuous Mean Noun Acc (all 76 nouns) ===")
    for c in CONDITIONS:
        vals75 = [f"{growth[c][str(n)]['mastered_75']['mean']:.1f}" for n in CLIP_COUNTS]
        valsc = [f"{growth[c][str(n)]['mean_noun_acc_pct']['mean']:.1f}%" for n in CLIP_COUNTS]
        flag = " [THRESHOLD-SPURT ARTIFACT RISK]" if growth[c]["threshold_spurt_artifact_flag"] else ""
        print(
            f"  {c:18s} | >=75%: {' -> '.join(vals75)} "
            f"(slope {growth[c]['early_slope_per_100clips']:.2f} -> {growth[c]['late_slope_per_100clips']:.2f}/100) | "
            f"cont: {' -> '.join(valsc)} "
            f"(slope {growth[c]['mean_acc_slope_early_pp_per_100clips']:.2f} -> {growth[c]['mean_acc_slope_late_pp_per_100clips']:.2f} pp/100){flag}"
        )


if __name__ == "__main__":
    main()
