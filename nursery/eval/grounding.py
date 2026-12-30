"""Unplugged Stage 2 cross-modal language grounding & grammar safety evaluations.

Evaluates an unplugged ``(CausalVideoEncoder, CausalLanguageEncoder)`` pair with
``ActionEncoder`` and ``WorldPredictor`` physically absent:
1. ``Machine-DevBench`` (``EgoBabyVLM`` lexical + grammatical image-text grounding
   across ``realistic`` and ``cartoon`` styles, using the exact length-debiased
   masked ``logsumexp`` alignment similarity trained by ``CausalNortonLoss``).
2. ``Zorro`` (13 minimal-pair grammatical phenomena via exact autoregressive
   log-probability ``log P(w_1..w_m, <eos> | <bos>)``).
3. ``LongTail-Swap`` & ``VP-Swap`` (``wordswap``, ``agrswap``, ``inflswap``, and
   ``visual`` property swaps across logarithmic frequency bins).
"""

from __future__ import annotations

import dataclasses
import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from nursery.data.tokenizer import BOS_ID, PAD_ID, encode_utterance
from nursery.eval.checkpoints import LoadedCheckpoint, preprocess_rgb_frames
from nursery.eval.probes import (
    choice_credit,
    clustered_bootstrap_ci,
    load_rgb_image,
    read_manifest_records,
)
from nursery.models.language import CausalLanguageEncoder

MACHINE_DEVBENCH_LEXICAL_POS: tuple[str, ...] = ("nouns", "verbs", "adjectives")
MACHINE_DEVBENCH_STYLES: tuple[str, ...] = ("realistic", "cartoon")
_LOW_FREQ_MERGE: frozenset[str] = frozenset({"[1,2)", "[2,4)"})

ZORRO_TASKS: tuple[str, ...] = (
    "anaphor_agreement",
    "argument_structure",
    "binding",
    "determiner_noun_agreement",
    "ellipsis",
    "filler_gap",
    "irregular_forms",
    "island_effects",
    "npi_licensing",
    "quantifiers",
    "subject_verb_agreement",
    "case_subjective_pronoun",
    "local_attractor",
)
ZORRO_PARADIGM_TO_TASK: dict[str, str] = {
    "agreement_subject_verb-": "subject_verb_agreement",
    "agreement_determiner_noun-": "determiner_noun_agreement",
    "anaphor_agreement-": "anaphor_agreement",
    "argument_structure-": "argument_structure",
    "binding-": "binding",
    "case-": "case_subjective_pronoun",
    "ellipsis-": "ellipsis",
    "filler-gap-": "filler_gap",
    "irregular-": "irregular_forms",
    "island-effects-": "island_effects",
    "local_attractor-": "local_attractor",
    "npi_licensing-": "npi_licensing",
    "quantifiers-": "quantifiers",
}

LTSWAP_TASK_TYPES: tuple[str, ...] = ("wordswap", "visual", "agrswap", "inflswap")
LTSWAP_NUM_BINS: int = 11  # [0,1), [1,2), [2,4), ..., [512, inf)
DEFAULT_STITCH_LAMBDAS: tuple[float, ...] = (1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)


@dataclass(frozen=True)
class StitchBridgeConfig:
    """Configuration for unlabeled Rung 4 (Q5) linear model-stitching calibration."""

    max_calib_images: int = 512
    ridge_lambdas: tuple[float, ...] = DEFAULT_STITCH_LAMBDAS
    val_fraction: float = 0.15
    batch_size: int = 32
    seed: int = 0
    use_bf16: bool = True


@dataclass(frozen=True)
class StitchBridgeFit:
    """Fitted linear model-stitching bridge ``B`` mapping source ``pooled_h`` -> target ``align`` space."""

    bridge: Tensor  # (D_src, D_align) float32 on CPU
    best_lambda: float
    n_calib_images: int
    calib_val_cos: float
    calib_train_cos: float


@dataclass(frozen=True)
class MachineDevBenchConfig:
    """Configuration for unplugged Machine-DevBench evaluation."""

    height: int = 256
    width: int = 256
    styles: tuple[str, ...] = MACHINE_DEVBENCH_STYLES
    lse_temp: float | None = None
    max_utt_tokens: int = 64
    batch_size: int = 32
    max_trials_per_task: int | None = None
    bootstrap_resamples: int = 1000
    seed: int = 0
    use_bf16: bool = True


@dataclass(frozen=True)
class ZorroConfig:
    """Configuration for Zorro minimal-pair grammatical evaluation."""

    max_seq_tokens: int = 128
    batch_size: int = 64
    max_pairs_per_task: int | None = None
    bootstrap_resamples: int = 1000
    seed: int = 0
    use_bf16: bool = True


@dataclass(frozen=True)
class LTSwapConfig:
    """Configuration for LongTail-Swap & VP-Swap minimal-pair evaluation."""

    task_types: tuple[str, ...] = LTSWAP_TASK_TYPES
    max_seq_tokens: int = 128
    batch_size: int = 64
    max_pairs_per_task: int | None = None
    bootstrap_resamples: int = 1000
    seed: int = 0
    use_bf16: bool = True


def _merge_freq_bin(label: str) -> str:
    return "[1,4)" if label in _LOW_FREQ_MERGE else label


def compute_norton_image_text_similarity(
    img_embed: Tensor,
    tok_align: Tensor,
    tok_ids: Tensor,
    *,
    lse_temp: float = 0.1,
    pad_token_id: int = PAD_ID,
) -> Tensor:
    """Compute ``(N_img, N_txt)`` length-debiased masked ``logsumexp`` similarity in fp32.

    Matches ``CausalNortonLoss.compute_fine_grained_similarity`` exactly: excludes
    ``<pad>`` and constant position-0 ``<bos>`` tokens whenever content/EOS tokens exist.
    """
    v = F.normalize(img_embed.float(), dim=-1)  # (N_img, D)
    u = F.normalize(tok_align.float(), dim=-1)  # (N_txt, L, D)

    raw_mask = tok_ids != pad_token_id
    non_bos = raw_mask & (tok_ids != BOS_ID)
    tok_mask = torch.where(non_bos.any(dim=-1, keepdim=True), non_bos, raw_mask)  # (N_txt, L)

    has_tok = tok_mask.any(dim=-1)  # (N_txt,)
    safe_mask = tok_mask.unsqueeze(0) | (~has_tok[None, :, None])  # (1, N_txt, L)

    sim_tok = torch.einsum("id,tld->itl", v, u)  # (N_img, N_txt, L)
    temp = max(float(lse_temp), 1e-4)
    scaled = (sim_tok / temp).masked_fill(~safe_mask, -1e4)
    counts = tok_mask.sum(dim=-1).clamp_min(1).to(dtype=torch.float32)  # (N_txt,)
    lse = torch.logsumexp(scaled, dim=-1) - torch.log(counts)[None, :]
    return (temp * lse).masked_fill(~has_tok[None, :], 0.0)


@torch.no_grad()
def _encode_unique_images_clip_embed(
    loaded: LoadedCheckpoint,
    image_paths: Sequence[Path],
    *,
    height: int,
    width: int,
    batch_size: int,
    use_bf16: bool,
    stitch_bridge: Tensor | None = None,
) -> dict[Path, Tensor]:
    unique_paths = list(dict.fromkeys(image_paths))
    if not unique_paths:
        return {}
    device = loaded.device
    device_type = device.type if device.type in ("cuda", "cpu") else "cpu"
    amp_enabled = use_bf16 and device.type == "cuda"
    ps = loaded.patch_size
    bridge_dev = stitch_bridge.to(device=device, dtype=torch.float32) if stitch_bridge is not None else None

    out_map: dict[Path, Tensor] = {}
    step = max(1, batch_size)
    for start in range(0, len(unique_paths), step):
        chunk_paths = unique_paths[start : start + step]
        imgs = torch.stack(
            [
                preprocess_rgb_frames(load_rgb_image(p), height=height, width=width, patch_size=ps)[0]
                for p in chunk_paths
            ],
            dim=0,
        ).to(device=device, non_blocking=True)
        with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=amp_enabled):
            enc = loaded.vision.encode_image_zero_shot(imgs)
        if bridge_dev is not None:
            pooled_h = enc["h"].float().mean(dim=1)
            emb = F.normalize(pooled_h @ bridge_dev, dim=-1).cpu()
        elif "clip_embed" in enc:
            emb = F.normalize(enc["clip_embed"].float(), dim=-1).cpu()
        else:
            emb = F.normalize(enc["h"].float().mean(dim=1), dim=-1).cpu()
        for p, vec in zip(chunk_paths, emb):
            out_map[p] = vec
    return out_map


@torch.no_grad()
def _encode_unique_texts_token_align(
    language: CausalLanguageEncoder,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    max_tokens: int,
    batch_size: int,
    device: torch.device,
    use_bf16: bool,
) -> dict[str, tuple[Tensor, Tensor]]:
    unique_texts = list(dict.fromkeys(texts))
    if not unique_texts:
        return {}
    max_len = min(int(max_tokens), int(language.config.max_seq_len))
    device_type = device.type if device.type in ("cuda", "cpu") else "cpu"
    amp_enabled = use_bf16 and device.type == "cuda"

    out_map: dict[str, tuple[Tensor, Tensor]] = {}
    step = max(1, batch_size)
    for start in range(0, len(unique_texts), step):
        chunk = unique_texts[start : start + step]
        ids_list = [encode_utterance(tokenizer, t, max_tokens=max_len)[0] for t in chunk]
        ids_t = torch.tensor(ids_list, dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=amp_enabled):
            lang_out = language(ids_t, compute_lm_loss=False)
        align_cpu = lang_out["token_align"].float().cpu()
        ids_cpu = ids_t.cpu()
        for txt, al, tid in zip(chunk, align_cpu, ids_cpu):
            out_map[txt] = (al, tid)
    return out_map


def _discover_machine_devbench_tasks(data_root: Path, style: str) -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    for pos in MACHINE_DEVBENCH_LEXICAL_POS:
        manifest = data_root / "Lexical" / pos.capitalize() / f"manifest_{pos}_{style}.json"
        if manifest.is_file():
            found.append((f"lex_{pos}", manifest))
    gram_root = data_root / "Grammatical"
    if gram_root.is_dir():
        for entry in sorted(gram_root.iterdir()):
            if not entry.is_dir() or not entry.name.startswith("gram_"):
                continue
            cat = entry.name[len("gram_") :]
            manifest = entry / f"manifest_grammatical_{cat}_{style}.json"
            if manifest.is_file():
                found.append((entry.name, manifest))
    return found


def _aggregate_machine_devbench_records(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_task[str(rec["task_name"])].append(rec)

    task_accs: dict[str, float] = {}
    lex_accs: list[float] = []
    gram_accs: list[float] = []

    for task_name in sorted(by_task):
        t_recs = by_task[task_name]
        if task_name.startswith("lex_"):
            bins: dict[str, list[float]] = defaultdict(list)
            for r in t_recs:
                b_lbl = _merge_freq_bin(str(r["freq_bin"]))
                bins[b_lbl].append(float(r["credit"]))
            bin_means = [sum(v) / float(len(v)) for v in bins.values() if v]
            t_acc = sum(bin_means) / float(len(bin_means)) if bin_means else 0.0
            lex_accs.append(t_acc)
        else:
            t_acc = sum(float(r["credit"]) for r in t_recs) / float(len(t_recs)) if t_recs else 0.0
            gram_accs.append(t_acc)
        task_accs[task_name] = t_acc

    lex_overall = (sum(lex_accs) / float(len(lex_accs))) if lex_accs else None
    gram_overall = (sum(gram_accs) / float(len(gram_accs))) if gram_accs else None
    present_types = [v for v in (lex_overall, gram_overall) if v is not None]
    overall = (sum(present_types) / float(len(present_types))) if present_types else 0.0

    return {
        "overall": overall,
        "lexical": lex_overall,
        "grammatical": gram_overall,
        "tasks": task_accs,
    }


def _machine_devbench_macro_weights(records: Sequence[dict[str, Any]]) -> dict[str, list[float]]:
    """Compute exact per-record macro weights matching ``_aggregate_machine_devbench_records``."""
    by_task: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        by_task[str(rec["task_name"])].append(idx)

    task_w = [0.0] * len(records)
    lex_tasks = [t for t in by_task if t.startswith("lex_")]
    gram_tasks = [t for t in by_task if not t.startswith("lex_")]

    for t in lex_tasks:
        bins: dict[str, list[int]] = defaultdict(list)
        for i in by_task[t]:
            bins[_merge_freq_bin(str(records[i]["freq_bin"]))].append(i)
        n_bins = float(len(bins))
        for b_idxs in bins.values():
            w = 1.0 / (n_bins * float(len(b_idxs)))
            for i in b_idxs:
                task_w[i] = w

    for t in gram_tasks:
        idxs = by_task[t]
        w = 1.0 / float(len(idxs))
        for i in idxs:
            task_w[i] = w

    n_types = float((1 if lex_tasks else 0) + (1 if gram_tasks else 0))
    overall_w = [0.0] * len(records)
    lex_w: list[float] = []
    gram_w: list[float] = []
    for i, rec in enumerate(records):
        if str(rec["task_name"]).startswith("lex_"):
            tw = task_w[i] / float(len(lex_tasks))
            lex_w.append(tw)
            overall_w[i] = tw / n_types
        else:
            tw = task_w[i] / float(len(gram_tasks))
            gram_w.append(tw)
            overall_w[i] = tw / n_types
    return {"overall": overall_w, "lexical": lex_w, "grammatical": gram_w}


@torch.no_grad()
def evaluate_machine_devbench(
    loaded: LoadedCheckpoint,
    language: CausalLanguageEncoder,
    tokenizer: Any,
    data_root: Path,
    *,
    config: MachineDevBenchConfig | None = None,
    stitch_bridge: Tensor | None = None,
) -> dict[str, Any]:
    """Evaluate unplugged cross-modal lexical & grammatical grounding on ``Machine-DevBench``."""
    if loaded.learner is not None:
        raise ValueError("Unplugged Machine-DevBench requires vision/language-only loading (learner must be None).")
    cfg = config or MachineDevBenchConfig()
    root = Path(data_root)
    if not root.is_dir():
        raise FileNotFoundError("Machine-DevBench data_root not found")

    loaded.vision.eval()
    language.eval()
    lse_temp = float(cfg.lse_temp if cfg.lse_temp is not None else loaded.config.loss.norton_lse_temp)
    pad_id = int(language.config.pad_token_id)

    all_records: list[dict[str, Any]] = []
    per_style_records: dict[str, list[dict[str, Any]]] = {}

    for style in cfg.styles:
        tasks = _discover_machine_devbench_tasks(root, style)
        if not tasks:
            continue
        style_trials: list[dict[str, Any]] = []
        img_paths: list[Path] = []
        texts: list[str] = []

        for task_name, manifest_path in tasks:
            raw_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            items = raw_data.get("items", [])
            if cfg.max_trials_per_task is not None:
                items = items[: cfg.max_trials_per_task]
            base_dir = manifest_path.parent
            is_lex = task_name.startswith("lex_")
            for idx, item in enumerate(items):
                if is_lex:
                    p0 = base_dir / str(item["image_positive"])
                    p1 = base_dir / str(item["image_negative"])
                    t0 = str(item["caption_positive"])
                    img_paths.extend([p0, p1])
                    texts.append(t0)
                    cluster = str(item.get("word") or item.get("target_word") or f"{task_name}_{idx}")
                    fbin = str(item.get("frequency_bin", "unknown"))
                    style_trials.append(
                        {
                            "task_name": task_name,
                            "is_lex": True,
                            "img_0": p0,
                            "img_1": p1,
                            "txt_a": t0,
                            "freq_bin": fbin,
                            "cluster": f"{task_name}:{cluster}",
                        }
                    )
                else:
                    p0 = base_dir / str(item["image_0"])
                    p1 = base_dir / str(item["image_1"])
                    ta = str(item["caption_a"])
                    tb = str(item["caption_b"])
                    img_paths.extend([p0, p1])
                    texts.extend([ta, tb])
                    cluster = str(
                        item.get("seq")
                        or item.get("pair_id")
                        or item.get("phenomenon")
                        or f"{task_name}_{idx}"
                    )
                    fbin = str(item.get("freq_bin", "unknown"))
                    style_trials.append(
                        {
                            "task_name": task_name,
                            "is_lex": False,
                            "img_0": p0,
                            "img_1": p1,
                            "txt_a": ta,
                            "txt_b": tb,
                            "freq_bin": fbin,
                            "cluster": f"{task_name}:{cluster}",
                        }
                    )

        img_map = _encode_unique_images_clip_embed(
            loaded,
            img_paths,
            height=cfg.height,
            width=cfg.width,
            batch_size=cfg.batch_size,
            use_bf16=cfg.use_bf16,
            stitch_bridge=stitch_bridge,
        )
        txt_map = _encode_unique_texts_token_align(
            language,
            tokenizer,
            texts,
            max_tokens=cfg.max_utt_tokens,
            batch_size=cfg.batch_size,
            device=loaded.device,
            use_bf16=cfg.use_bf16,
        )

        scored_style: list[dict[str, Any]] = []
        for tr in style_trials:
            v_pair = torch.stack([img_map[tr["img_0"]], img_map[tr["img_1"]]], dim=0)
            if tr["is_lex"]:
                al_a, id_a = txt_map[tr["txt_a"]]
                sim = compute_norton_image_text_similarity(
                    v_pair, al_a.unsqueeze(0), id_a.unsqueeze(0), lse_temp=lse_temp, pad_token_id=pad_id
                )
                cred = choice_credit(float(sim[0, 0].item()), float(sim[1, 0].item()))
            else:
                al_a, id_a = txt_map[tr["txt_a"]]
                al_b, id_b = txt_map[tr["txt_b"]]
                sim = compute_norton_image_text_similarity(
                    v_pair,
                    torch.stack([al_a, al_b], dim=0),
                    torch.stack([id_a, id_b], dim=0),
                    lse_temp=lse_temp,
                    pad_token_id=pad_id,
                )
                matched = float((sim[0, 0] + sim[1, 1]).item())
                mismatched = float((sim[0, 1] + sim[1, 0]).item())
                cred = choice_credit(matched, mismatched)

            rec = {
                "style": style,
                "task_name": tr["task_name"],
                "freq_bin": tr["freq_bin"],
                "cluster": tr["cluster"],
                "credit": cred,
            }
            scored_style.append(rec)
            all_records.append(rec)
        per_style_records[style] = scored_style

    if not all_records:
        raise RuntimeError("No Machine-DevBench tasks/trials found under data_root")

    pooled = _aggregate_machine_devbench_records(all_records)
    result: dict[str, Any] = {
        "benchmark": "machine_devbench",
        **loaded.metadata_fields(),
        "height": cfg.height,
        "width": cfg.width,
        "lse_temp": lse_temp,
        "n_styles": len(per_style_records),
        "n_trials": len(all_records),
        "chance": 0.5,
        "overall_acc": round(pooled["overall"], 6),
    }
    if pooled["lexical"] is not None:
        result["lexical_acc"] = round(pooled["lexical"], 6)
    if pooled["grammatical"] is not None:
        result["grammatical_acc"] = round(pooled["grammatical"], 6)
    for t_name, t_acc in sorted(pooled["tasks"].items()):
        result[f"{t_name}_acc"] = round(t_acc, 6)

    for style, s_recs in sorted(per_style_records.items()):
        s_agg = _aggregate_machine_devbench_records(s_recs)
        result[f"{style}_overall_acc"] = round(s_agg["overall"], 6)
        if s_agg["lexical"] is not None:
            result[f"{style}_lexical_acc"] = round(s_agg["lexical"], 6)
        if s_agg["grammatical"] is not None:
            result[f"{style}_grammatical_acc"] = round(s_agg["grammatical"], 6)

    if cfg.bootstrap_resamples > 0:
        w_map = _machine_devbench_macro_weights(all_records)
        credits = [float(r["credit"]) for r in all_records]
        clusters = [str(r["cluster"]) for r in all_records]
        lo, hi = clustered_bootstrap_ci(
            credits,
            cluster_ids=clusters,
            weights=w_map["overall"],
            n_resamples=cfg.bootstrap_resamples,
            seed=cfg.seed,
        )
        result["overall_acc_ci95_lo"], result["overall_acc_ci95_hi"] = round(lo, 6), round(hi, 6)
        lex_pairs = [(float(r["credit"]), str(r["cluster"])) for r in all_records if str(r["task_name"]).startswith("lex_")]
        if lex_pairs:
            llo, lhi = clustered_bootstrap_ci(
                [v for v, _ in lex_pairs],
                cluster_ids=[c for _, c in lex_pairs],
                weights=w_map["lexical"],
                n_resamples=cfg.bootstrap_resamples,
                seed=cfg.seed + 1,
            )
            result["lexical_acc_ci95_lo"], result["lexical_acc_ci95_hi"] = round(llo, 6), round(lhi, 6)
        gram_pairs = [(float(r["credit"]), str(r["cluster"])) for r in all_records if str(r["task_name"]).startswith("gram_")]
        if gram_pairs:
            glo, ghi = clustered_bootstrap_ci(
                [v for v, _ in gram_pairs],
                cluster_ids=[c for _, c in gram_pairs],
                weights=w_map["grammatical"],
                n_resamples=cfg.bootstrap_resamples,
                seed=cfg.seed + 2,
            )
            result["grammatical_acc_ci95_lo"], result["grammatical_acc_ci95_hi"] = round(glo, 6), round(ghi, 6)

    return result


@torch.no_grad()
def score_causal_lm_sentences(
    language: CausalLanguageEncoder,
    tokenizer: Any,
    sentences: Sequence[str],
    *,
    max_seq_tokens: int = 128,
    batch_size: int = 64,
    device: torch.device | None = None,
    use_bf16: bool = True,
) -> list[float]:
    """Compute exact autoregressive sentence log-probabilities ``log P(w_1..w_m, <eos> | <bos>)``."""
    if not sentences:
        return []
    dev = device if device is not None else next(language.parameters()).device
    device_type = dev.type if dev.type in ("cuda", "cpu") else "cpu"
    amp_enabled = use_bf16 and dev.type == "cuda"
    max_len = min(int(max_seq_tokens), int(language.config.max_seq_len))
    pad_id = int(language.config.pad_token_id)

    unique = list(dict.fromkeys(sentences))
    score_map: dict[str, float] = {}
    step = max(1, batch_size)

    for start in range(0, len(unique), step):
        chunk = unique[start : start + step]
        ids_list = [encode_utterance(tokenizer, s, max_tokens=max_len)[0] for s in chunk]
        ids_t = torch.tensor(ids_list, dtype=torch.long, device=dev)
        with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=amp_enabled):
            logits = language(ids_t, compute_lm_loss=False)["logits"]

        shift_logits = logits[:, :-1, :].float()
        shift_targets = ids_t[:, 1:]
        tok_nll = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.shape[-1]),
            shift_targets.reshape(-1),
            ignore_index=pad_id,
            reduction="none",
        ).reshape(ids_t.shape[0], -1)
        valid = (shift_targets != pad_id).float()
        seq_log_probs = (-(tok_nll * valid).sum(dim=-1)).cpu().tolist()
        for sent, ll in zip(chunk, seq_log_probs):
            score_map[sent] = float(ll)

    return [score_map[s] for s in sentences]


def _zorro_task_from_stem(stem: str) -> str:
    matches = [
        (len(prefix), task)
        for prefix, task in ZORRO_PARADIGM_TO_TASK.items()
        if stem.startswith(prefix)
    ]
    return max(matches)[1] if matches else stem


def _load_zorro_pairs(data_dir: Path, *, max_pairs_per_task: int | None = None) -> dict[str, list[tuple[str, str]]]:
    tasks_out: dict[str, list[tuple[str, str]]] = {}
    for task in ZORRO_TASKS:
        json_path = data_dir / f"{task}.json"
        if not json_path.is_file():
            continue
        recs = read_manifest_records(json_path)
        if max_pairs_per_task is not None:
            recs = recs[:max_pairs_per_task]
        pairs = [(str(r["sentence_good"]), str(r["sentence_bad"])) for r in recs]
        if pairs:
            tasks_out[task] = pairs

    if tasks_out:
        return tasks_out

    # Also support raw phueb/Zorro sentences/babyberta/*.txt alternating (bad, good) lines,
    # grouping the 23 paradigm files into the canonical 13 Zorro grammatical phenomena.
    txt_files = sorted(p for p in data_dir.glob("*.txt") if not p.name.startswith("."))
    for txt in txt_files:
        lines = [
            ln.strip().replace(" .", ".").replace(" ?", "?")
            for ln in txt.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        pairs = [(lines[i + 1], lines[i]) for i in range(0, len(lines) - 1, 2)]
        if pairs:
            task_key = _zorro_task_from_stem(txt.stem)
            tasks_out.setdefault(task_key, []).extend(pairs)
    if max_pairs_per_task is not None:
        for task_key in list(tasks_out):
            tasks_out[task_key] = tasks_out[task_key][:max_pairs_per_task]
    return tasks_out


@torch.no_grad()
def evaluate_zorro(
    loaded: LoadedCheckpoint,
    language: CausalLanguageEncoder,
    tokenizer: Any,
    data_dir: Path,
    *,
    config: ZorroConfig | None = None,
) -> dict[str, Any]:
    """Evaluate unimodal causal LM grammar safety across Zorro minimal-pair phenomena."""
    cfg = config or ZorroConfig()
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError("Zorro data_dir not found")

    tasks_map = _load_zorro_pairs(root, max_pairs_per_task=cfg.max_pairs_per_task)
    if not tasks_map:
        raise ValueError("No Zorro task files found in data_dir")

    ordered_tasks = sorted(tasks_map)
    language.eval()
    all_sents: list[str] = []
    for task_name in ordered_tasks:
        for good, bad in tasks_map[task_name]:
            all_sents.extend([good, bad])

    ll_list = score_causal_lm_sentences(
        language,
        tokenizer,
        all_sents,
        max_seq_tokens=cfg.max_seq_tokens,
        batch_size=cfg.batch_size,
        device=loaded.device,
        use_bf16=cfg.use_bf16,
    )

    cursor = 0
    task_accs: dict[str, float] = {}
    all_credits: list[float] = []
    all_clusters: list[str] = []
    all_weights: list[float] = []
    for task_name in ordered_tasks:
        pairs = tasks_map[task_name]
        pair_w = 1.0 / float(len(pairs))
        t_creds: list[float] = []
        for idx, _ in enumerate(pairs):
            ll_good = ll_list[cursor]
            ll_bad = ll_list[cursor + 1]
            cursor += 2
            cred = choice_credit(ll_good, ll_bad)
            t_creds.append(cred)
            all_credits.append(cred)
            all_clusters.append(f"{task_name}_{idx // 10}")
            all_weights.append(pair_w)
        task_accs[task_name] = sum(t_creds) / float(len(t_creds))

    macro_acc = sum(task_accs.values()) / float(len(task_accs))
    micro_acc = sum(all_credits) / float(len(all_credits))
    result: dict[str, Any] = {
        "benchmark": "zorro",
        **loaded.metadata_fields(),
        "n_tasks": len(task_accs),
        "n_pairs": len(all_credits),
        "chance": 0.5,
        "zorro_acc": round(macro_acc, 6),
        "zorro_micro_acc": round(micro_acc, 6),
    }
    for t_name, t_acc in sorted(task_accs.items()):
        result[f"zorro_{t_name}_acc"] = round(t_acc, 6)

    if cfg.bootstrap_resamples > 0:
        lo, hi = clustered_bootstrap_ci(
            all_credits,
            cluster_ids=all_clusters,
            weights=all_weights,
            n_resamples=cfg.bootstrap_resamples,
            seed=cfg.seed,
        )
        result["zorro_acc_ci95_lo"], result["zorro_acc_ci95_hi"] = round(lo, 6), round(hi, 6)
    return result


def _is_char_word_match(sent: str, idx: int, word: str) -> bool:
    end = idx + len(word)
    if idx < 0 or end > len(sent) or sent[idx:end].lower() != word.lower():
        return False
    left_ok = idx == 0 or not sent[idx - 1].isalnum()
    right_ok = end == len(sent) or not sent[end].isalnum()
    return left_ok and right_ok


def _swap_ltswap_words(w1: str, ig1: int, g1: str, w2: str, ig2: int, g2: str) -> tuple[str, str]:
    """Swap ``(w1, w2)`` between ``(g1, g2)`` matching ``egobabyvlm/evaluation/text/ltswap.py``."""
    if _is_char_word_match(g1, ig1, w1) and _is_char_word_match(g2, ig2, w2):
        gg1 = g1[:ig1] + w2 + g1[ig1 + len(w1) :]
        gg2 = g2[:ig2] + w1 + g2[ig2 + len(w2) :]
        return (gg1[0].upper() + gg1[1:] if gg1 else gg1), (gg2[0].upper() + gg2[1:] if gg2 else gg2)

    p1 = g1.split(" ")
    p2 = g2.split(" ")
    if not (0 <= ig1 < len(p1) and 0 <= ig2 < len(p2)):
        raise IndexError("Swap index out of range")
    p1[ig1], p2[ig2] = w2, w1
    gg1 = " ".join(p1)
    gg2 = " ".join(p2)
    return (gg1[0].upper() + gg1[1:] if gg1 else gg1), (gg2[0].upper() + gg2[1:] if gg2 else gg2)


def _parse_ltswap_line(line: str, task_type: str) -> dict[str, Any] | None:
    fields = line.rstrip("\r\n").split("|")
    try:
        if task_type == "wordswap":
            bin_val, rule, w1, _s1, _i1, g1, ig1, w2, _s2, _i2, g2, ig2 = fields
            subtask = rule.split("_")[0].upper()
        elif task_type == "visual":
            bin_val, rule, w1, g1, ig1, w2, g2, ig2 = fields
            if not ((w1.strip() in g1) and (w2.strip() in g2)):
                return None
            subtask = rule.split("_")[0].upper() or "VISUAL"
        elif task_type == "inflswap":
            bin_val, rule, w1, g1, ig1, w2, g2, ig2 = fields
            subtask = rule.upper()
        elif task_type == "agrswap":
            bin_val, rule, w1, g1, ig1, w2, g2, ig2 = fields
            if "SHORT" in rule or "DET" in rule:
                subtask = "SHORT"
            elif "LONG" in rule:
                subtask = "LONG"
            else:
                subtask = rule.upper()
        else:
            return None

        b_int = int(bin_val)
        if not (0 <= b_int < LTSWAP_NUM_BINS):
            return None
        gg1, gg2 = _swap_ltswap_words(w1, int(ig1), g1, w2, int(ig2), g2)
        return {"bin": b_int, "subtask": subtask, "g1": g1, "g2": g2, "gg1": gg1, "gg2": gg2}
    except (ValueError, IndexError):
        return None


def _discover_ltswap_files(data_dir: Path, task_types: Sequence[str]) -> dict[str, list[Path]]:
    base = data_dir / "babyview" if (data_dir / "babyview").is_dir() else data_dir
    patterns = {
        "wordswap": "wordswap_pairs.txt",
        "agrswap": "agrswap_pairs.txt",
        "inflswap": "inflswap_pairs.txt",
        "visual": "vp_swap_*_pairs.txt",
    }
    found: dict[str, list[Path]] = {}
    for tt in task_types:
        pat = patterns.get(tt, f"{tt}_pairs.txt")
        if "*" in pat:
            matches = sorted(p for p in base.glob(pat) if p.is_file() and not p.name.startswith("."))
            if matches:
                found[tt] = matches
        else:
            cand = base / pat
            if cand.is_file():
                found[tt] = [cand]
    return found


@torch.no_grad()
def evaluate_ltswap(
    loaded: LoadedCheckpoint,
    language: CausalLanguageEncoder,
    tokenizer: Any,
    data_dir: Path,
    *,
    config: LTSwapConfig | None = None,
) -> dict[str, Any]:
    """Evaluate LongTail-Swap (``wordswap``, ``agrswap``, ``inflswap``) & ``VP-Swap`` (``visual``)."""
    cfg = config or LTSwapConfig()
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError("LT-Swap data_dir not found")

    files_by_task = _discover_ltswap_files(root, cfg.task_types)
    if not files_by_task:
        raise ValueError("No LT-Swap / VP-Swap *_pairs.txt files found in data_dir")

    language.eval()
    parsed_by_task: dict[str, list[dict[str, Any]]] = {}
    all_sents: list[str] = []

    for tt, paths in sorted(files_by_task.items()):
        parsed_list: list[dict[str, Any]] = []
        for p in paths:
            for raw_line in p.read_text(encoding="utf-8").splitlines():
                if not raw_line.strip():
                    continue
                item = _parse_ltswap_line(raw_line, tt)
                if item is not None:
                    parsed_list.append(item)
                    if cfg.max_pairs_per_task is not None and len(parsed_list) >= cfg.max_pairs_per_task:
                        break
            if cfg.max_pairs_per_task is not None and len(parsed_list) >= cfg.max_pairs_per_task:
                break
        if parsed_list:
            parsed_by_task[tt] = parsed_list
            for it in parsed_list:
                all_sents.extend([it["g1"], it["g2"], it["gg1"], it["gg2"]])

    if not parsed_by_task:
        raise ValueError("LT-Swap pair files contained 0 valid parsable trials")

    ll_list = score_causal_lm_sentences(
        language,
        tokenizer,
        all_sents,
        max_seq_tokens=cfg.max_seq_tokens,
        batch_size=cfg.batch_size,
        device=loaded.device,
        use_bf16=cfg.use_bf16,
    )

    cursor = 0
    result: dict[str, Any] = {
        "benchmark": "ltswap",
        **loaded.metadata_fields(),
        "chance": 0.5,
    }
    task_macro_accs: list[float] = []
    total_pairs = 0

    for tt, items in sorted(parsed_by_task.items()):
        cell_credits: dict[tuple[int, str], list[float]] = defaultdict(list)
        paired_cell_credits: dict[tuple[int, str], list[float]] = defaultdict(list)
        t_credits: list[float] = []
        t_clusters: list[str] = []
        bins_seen: set[int] = set()
        subs_seen: set[str] = set()

        for idx, it in enumerate(items):
            ll_g1, ll_g2, ll_gg1, ll_gg2 = ll_list[cursor : cursor + 4]
            cursor += 4
            # Official EgoBabyVLM LT-Swap protocol: score (g1 > b1) and (g2 > b2) as two
            # separate minimal-pair comparisons so rare-vs-frequent unigram bias is preserved.
            cred = 0.5 * (choice_credit(ll_g1, ll_gg1) + choice_credit(ll_g2, ll_gg2))
            paired_cred = choice_credit(ll_g1 + ll_g2, ll_gg1 + ll_gg2)
            b_idx, sub = int(it["bin"]), str(it["subtask"])
            cell_credits[(b_idx, sub)].append(cred)
            paired_cell_credits[(b_idx, sub)].append(paired_cred)
            bins_seen.add(b_idx)
            subs_seen.add(sub)
            t_credits.append(cred)
            t_clusters.append(f"{tt}_b{b_idx}_{idx // 5}")

        # Bin-then-subtask macro average (preserving true 0.0 accuracy cells when count > 0!).
        bin_means: list[float] = []
        paired_bin_means: list[float] = []
        active_subs_per_bin: dict[int, int] = {}
        for b_idx in sorted(bins_seen):
            sub_vals = [
                sum(cell_credits[(b_idx, sub)]) / float(len(cell_credits[(b_idx, sub)]))
                for sub in sorted(subs_seen)
                if cell_credits.get((b_idx, sub))
            ]
            paired_sub_vals = [
                sum(paired_cell_credits[(b_idx, sub)]) / float(len(paired_cell_credits[(b_idx, sub)]))
                for sub in sorted(subs_seen)
                if paired_cell_credits.get((b_idx, sub))
            ]
            if sub_vals:
                bin_means.append(sum(sub_vals) / float(len(sub_vals)))
                paired_bin_means.append(sum(paired_sub_vals) / float(len(paired_sub_vals)))
                active_subs_per_bin[b_idx] = len(sub_vals)

        t_acc = sum(bin_means) / float(len(bin_means)) if bin_means else 0.0
        t_paired_acc = sum(paired_bin_means) / float(len(paired_bin_means)) if paired_bin_means else 0.0
        key_name = "vp_swap_acc" if tt == "visual" else f"{tt}_acc"
        paired_key_name = "vp_swap_paired_acc" if tt == "visual" else f"{tt}_paired_acc"
        result[key_name] = round(t_acc, 6)
        result[paired_key_name] = round(t_paired_acc, 6)
        result[f"{tt}_micro_acc"] = round(sum(t_credits) / float(len(t_credits)), 6)
        result[f"{tt}_n_pairs"] = len(t_credits)
        task_macro_accs.append(t_acc)
        total_pairs += len(t_credits)

        if cfg.bootstrap_resamples > 0 and active_subs_per_bin:
            n_active_bins = float(len(active_subs_per_bin))
            t_weights = [
                1.0
                / (
                    n_active_bins
                    * float(active_subs_per_bin[int(it["bin"])])
                    * float(len(cell_credits[(int(it["bin"]), str(it["subtask"]))]))
                )
                for it in items
            ]
            lo, hi = clustered_bootstrap_ci(
                t_credits,
                cluster_ids=t_clusters,
                weights=t_weights,
                n_resamples=cfg.bootstrap_resamples,
                seed=cfg.seed,
            )
            result[f"{key_name}_ci95_lo"], result[f"{key_name}_ci95_hi"] = round(lo, 6), round(hi, 6)

    result["n_tasks"] = len(task_macro_accs)
    result["n_pairs"] = total_pairs
    result["ltswap_macro_acc"] = round(sum(task_macro_accs) / float(len(task_macro_accs)), 6)
    return result


def collect_calibration_images_from_batches(
    batches: Sequence[dict[str, Any]] | Any,
    *,
    max_images: int = 512,
    primary_clips_per_stretch: int = 2,
) -> Tensor:
    """Extract up to ``max_images`` unlabeled RGB frames ``(N, 3, H, W)`` from stretch batches.

    Prioritizes up to ``primary_clips_per_stretch`` well-spaced clips per stretch across
    batches first so calibration spans broad held-out recordings rather than concentrating
    all 8 correlated clips from the earliest stretches, while deterministically topping up
    from remaining buffered clips when small datasets or tests have fewer total stretches.
    """
    if max_images <= 0:
        raise ValueError(f"max_images must be > 0, got {max_images}")
    if primary_clips_per_stretch <= 0:
        raise ValueError(f"primary_clips_per_stretch must be > 0, got {primary_clips_per_stretch}")

    primary: list[Tensor] = []
    overflow: list[Tensor] = []
    primary_count = 0
    overflow_budget = max_images

    for batch in batches:
        frames = batch.get("frames") if isinstance(batch, dict) else None
        if not isinstance(frames, Tensor):
            continue
        if frames.ndim == 6:
            # (B, M, K, 3, H, W) -> middle frame K // 2 of each clip -> (B, M, 3, H, W)
            bsz, m_clips, k_frames, ch, height, width = frames.shape
            mid_bm = frames[:, :, k_frames // 2]
            if m_clips <= primary_clips_per_stretch:
                prim_idx = list(range(m_clips))
                rem_idx: list[int] = []
            else:
                step = max(1, m_clips // primary_clips_per_stretch)
                prim_idx = [min(m_clips - 1, i * step) for i in range(primary_clips_per_stretch)]
                prim_set = set(prim_idx)
                rem_idx = [i for i in range(m_clips) if i not in prim_set]
            prim_frames = mid_bm[:, prim_idx].reshape(bsz * len(prim_idx), ch, height, width)
            rem_frames = (
                mid_bm[:, rem_idx].reshape(bsz * len(rem_idx), ch, height, width) if rem_idx else None
            )
        elif frames.ndim == 5:
            n_clips, k_frames, ch, height, width = frames.shape
            prim_frames = frames[:, k_frames // 2].reshape(n_clips, ch, height, width)
            rem_frames = None
        elif frames.ndim == 4:
            prim_frames = frames
            rem_frames = None
        else:
            raise ValueError(f"Expected 4D-6D frames tensor in calibration batch, got {tuple(frames.shape)}")

        take = min(max_images - primary_count, int(prim_frames.shape[0]))
        if take > 0:
            primary.append(prim_frames[:take].detach().float().cpu())
            primary_count += take
        if rem_frames is not None and overflow_budget > 0 and primary_count < max_images:
            rem_take = min(overflow_budget, int(rem_frames.shape[0]))
            if rem_take > 0:
                overflow.append(rem_frames[:rem_take].detach().float().cpu())
                overflow_budget -= rem_take
        if primary_count >= max_images:
            break

    if not primary:
        raise ValueError("Calibration batches yielded 0 frames for linear model stitching.")
    if primary_count < max_images and overflow:
        need = max_images - primary_count
        extra = torch.cat(overflow, dim=0)[:need]
        return torch.cat([*primary, extra], dim=0)
    return torch.cat(primary, dim=0)


@torch.no_grad()
def _extract_stitch_calibration_features(
    loaded: LoadedCheckpoint,
    calib_images: Tensor,
    *,
    as_target_align: bool,
    batch_size: int,
    use_bf16: bool,
) -> Tensor:
    device = loaded.device
    device_type = device.type if device.type in ("cuda", "cpu") else "cpu"
    amp_enabled = use_bf16 and device.type == "cuda"
    ps = loaded.patch_size
    _, _, height, width = calib_images.shape
    if height % ps != 0 or width % ps != 0:
        target_h = max(ps, (height // ps) * ps)
        target_w = max(ps, (width // ps) * ps)
        images = F.interpolate(calib_images.float(), size=(target_h, target_w), mode="bilinear", align_corners=False)
    else:
        images = calib_images.float()

    loaded.vision.eval()
    align_proj = getattr(loaded.vision, "align_proj", None) if as_target_align else None
    chunks: list[Tensor] = []
    step = max(1, int(batch_size))
    for start in range(0, int(images.shape[0]), step):
        chunk = images[start : start + step].to(device=device, non_blocking=True)
        with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=amp_enabled):
            enc = loaded.vision.encode_image_zero_shot(chunk)
            pooled_h = enc["h"].float().mean(dim=1)
            if as_target_align:
                if isinstance(align_proj, torch.nn.Module):
                    out_vec = align_proj(pooled_h).float()
                elif "clip_embed" in enc:
                    out_vec = enc["clip_embed"].float()
                else:
                    out_vec = pooled_h
            else:
                out_vec = pooled_h
        chunks.append(out_vec.cpu())
    return torch.cat(chunks, dim=0)


def _solve_homogeneous_ridge(x: Tensor, y: Tensor, lam: float) -> Tensor:
    """Solve ``argmin_B ||X B - Y||_F^2 + lam * ||B||_F^2`` in float64."""
    x64 = x.to(dtype=torch.float64)
    y64 = y.to(dtype=torch.float64)
    d_in = int(x64.shape[1])
    gram = x64.T @ x64
    rhs = x64.T @ y64
    reg = gram + float(lam) * torch.eye(d_in, dtype=torch.float64, device=gram.device)
    try:
        sol = torch.linalg.solve(reg, rhs)
    except RuntimeError:
        sol = torch.linalg.lstsq(reg, rhs).solution
    return sol.to(dtype=torch.float32)


def _mean_aligned_cosine(pred: Tensor, target: Tensor) -> float:
    p_n = F.normalize(pred.float(), dim=-1, eps=1e-8)
    t_n = F.normalize(target.float(), dim=-1, eps=1e-8)
    return float((p_n * t_n).sum(dim=-1).mean().item())


@torch.no_grad()
def fit_linear_stitch_bridge(
    source_loaded: LoadedCheckpoint,
    target_loaded: LoadedCheckpoint,
    calib_images: Tensor,
    *,
    config: StitchBridgeConfig | None = None,
) -> StitchBridgeFit:
    """Fit a zero-bias linear model-stitching bridge ``B`` on unlabeled calibration images.

    Maps ``source_loaded.vision`` pooled ``H`` features into ``target_loaded.vision``'s
    alignment projection space without touching any ``Machine-DevBench`` images or labels.
    """
    if source_loaded.learner is not None or target_loaded.learner is not None:
        raise ValueError("Unplugged model stitching requires vision-only loading (learner must be None).")
    if calib_images.ndim != 4 or int(calib_images.shape[1]) != 3 or int(calib_images.shape[0]) < 1:
        raise ValueError(
            f"calib_images must have shape (N >= 1, 3, H, W), got {tuple(calib_images.shape)}"
        )
    cfg = config or StitchBridgeConfig()
    if not cfg.ridge_lambdas or any(float(lam) <= 0.0 for lam in cfg.ridge_lambdas):
        raise ValueError("StitchBridgeConfig.ridge_lambdas must be a non-empty sequence of positive floats")
    if not (0.0 <= cfg.val_fraction < 1.0):
        raise ValueError(f"StitchBridgeConfig.val_fraction must be in [0, 1), got {cfg.val_fraction}")

    selected = calib_images[: cfg.max_calib_images] if cfg.max_calib_images > 0 else calib_images
    x_all = _extract_stitch_calibration_features(
        source_loaded,
        selected,
        as_target_align=False,
        batch_size=cfg.batch_size,
        use_bf16=cfg.use_bf16,
    )
    y_all = _extract_stitch_calibration_features(
        target_loaded,
        selected,
        as_target_align=True,
        batch_size=cfg.batch_size,
        use_bf16=cfg.use_bf16,
    )

    n_total = int(x_all.shape[0])
    if n_total >= 4 and cfg.val_fraction > 0.0:
        # Keep contiguous recording tails in held-out calibration slice to avoid adjacent-clip leakage.
        n_val = max(1, min(n_total - 1, round(n_total * cfg.val_fraction)))
        n_tr = n_total - n_val
        x_tr, y_tr = x_all[:n_tr], y_all[:n_tr]
        x_val, y_val = x_all[n_tr:], y_all[n_tr:]
    else:
        x_tr, y_tr = x_all, y_all
        x_val, y_val = x_all, y_all

    best_lam = float(cfg.ridge_lambdas[0])
    best_val_cos = -2.0
    for lam in cfg.ridge_lambdas:
        cand = _solve_homogeneous_ridge(x_tr, y_tr, float(lam))
        val_cos = _mean_aligned_cosine(x_val @ cand, y_val)
        if val_cos > best_val_cos:
            best_val_cos = val_cos
            best_lam = float(lam)

    final_bridge = _solve_homogeneous_ridge(x_all, y_all, best_lam)
    train_cos = _mean_aligned_cosine(x_all @ final_bridge, y_all)
    return StitchBridgeFit(
        bridge=final_bridge,
        best_lambda=best_lam,
        n_calib_images=n_total,
        calib_val_cos=best_val_cos,
        calib_train_cos=train_cos,
    )


@torch.no_grad()
def evaluate_stitched_machine_devbench(
    source_loaded: LoadedCheckpoint,
    target_loaded: LoadedCheckpoint,
    target_language: CausalLanguageEncoder,
    target_tokenizer: Any,
    calib_images: Tensor,
    data_root: Path,
    *,
    source_label: str,
    target_label: str,
    mdb_config: MachineDevBenchConfig | None = None,
    stitch_config: StitchBridgeConfig | None = None,
) -> dict[str, Any]:
    """Fit an unlabeled linear bridge ``source_vision -> target_align`` and evaluate on ``Machine-DevBench``."""
    fit = fit_linear_stitch_bridge(
        source_loaded,
        target_loaded,
        calib_images,
        config=stitch_config,
    )
    base_mdb = mdb_config or MachineDevBenchConfig()
    resolved_mdb = (
        base_mdb
        if base_mdb.lse_temp is not None
        else dataclasses.replace(base_mdb, lse_temp=float(target_loaded.config.loss.norton_lse_temp))
    )
    mdb_res = evaluate_machine_devbench(
        source_loaded,
        target_language,
        target_tokenizer,
        data_root,
        config=resolved_mdb,
        stitch_bridge=fit.bridge,
    )
    out = dict(mdb_res)
    out.update(target_loaded.metadata_fields())
    out["benchmark"] = "model_stitching"
    out["source_run"] = source_label
    out["source_control_arm"] = source_loaded.control_arm
    out["source_step"] = source_loaded.step
    out["source_frame_views_seen"] = source_loaded.frame_views_seen
    out["target_run"] = target_label
    out["target_control_arm"] = target_loaded.control_arm
    out["target_step"] = target_loaded.step
    out["target_frame_views_seen"] = target_loaded.frame_views_seen
    out["stitch_best_lambda"] = fit.best_lambda
    out["stitch_n_calib_images"] = fit.n_calib_images
    out["stitch_calib_val_cos"] = round(fit.calib_val_cos, 6)
    out["stitch_calib_train_cos"] = round(fit.calib_train_cos, 6)
    return out
