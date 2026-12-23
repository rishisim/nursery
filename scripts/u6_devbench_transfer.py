"""Step U6 Part 2: Konkle 60-Object Transfer, DevBench LWL, and THINGS Human Similarity RSA."""

from __future__ import annotations

import argparse
import csv
import io
import json
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import scipy.io
from scipy import stats
import torch
from torch.nn import functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

from nursery.learner import _upstream_module
from nursery.unified.evaluate import STUDY, U2_FROZEN, choice_credits, load_checkpoint, sentence_inputs, step9_subset
from nursery.unified.u2_data import training_rows

CONDITIONS = ["V+G+B", "V+G", "V", "CLIP-Global", "BabyLLaVA-Nursery"]
SEEDS = [0, 1, 2, 3, 4]

DEVBENCH_RAW = "https://raw.githubusercontent.com/alvinwmtan/dev-bench/master"
THINGS_MAT_URL = "https://osf.io/download/w75eu/"

NOUN_ALIASES = {
    "socks": "sock",
    "leaves": "leaf",
    "phone": "telephone",
    "bike": "bicycle",
    "glasses": "eyeglasses",
}
INV_ALIAS = {v: k for k, v in NOUN_ALIASES.items()}
INV_ALIAS["tv"] = "tv"
INV_ALIAS["television"] = "tv"


def download_cached(url: str, dest: Path, binary: bool = False) -> Path:
    """Download URL to dest if not already cached."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "nursery-u6-transfer"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    if binary:
        dest.write_bytes(data)
    else:
        dest.write_text(data.decode("utf-8"), encoding="utf-8")
    return dest


def norm_word(w: str, nursery_vocab: set[str]) -> str | None:
    w = w.strip().lower()
    if w in nursery_vocab:
        return w
    if w in INV_ALIAS and INV_ALIAS[w] in nursery_vocab:
        return INV_ALIAS[w]
    return None


@torch.no_grad()
def embed_images(
    image_paths: list[Path],
    encoder_id: str,
    hf_cache_dir: Path | None,
    device: str,
    batch_size: int = 32,
) -> torch.Tensor:
    """Embed images with frozen vision backbone -> [N, T, 768] float16 tensor."""
    model_id = encoder_id
    local_only = False
    if hf_cache_dir is not None and hf_cache_dir.exists():
        repo_dir = f"models--{encoder_id.replace('/', '--')}"
        snaps = sorted((hf_cache_dir / "hub" / repo_dir / "snapshots").glob("*"))
        if snaps:
            model_id = str(snaps[0])
            local_only = True
    processor = AutoImageProcessor.from_pretrained(model_id, local_files_only=local_only)
    encoder = AutoModel.from_pretrained(model_id, local_files_only=local_only).to(device).eval()

    chunks = []
    for start in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[start : start + batch_size]
        imgs = [Image.open(p).convert("RGB") for p in batch_paths]
        inputs = processor(images=imgs, return_tensors="pt").to(device)
        out = encoder(**inputs).last_hidden_state.to(torch.float16).cpu()
        chunks.append(out)
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def encode_single_words(model, words: list[str], vocab: dict[str, int], device: str) -> torch.Tensor:
    """Return [len(words), D] unit-normalized text embeddings (for contrastive / RSA)."""
    w_t, c_t, _ = sentence_inputs(words, vocab, device)
    if hasattr(model, "enc_text"):
        return model.enc_text(w_t, c_t)
    # BabyLLaVANursery: use CausalLanguage.encode
    return model.language.encode(w_t, c_t)


@torch.no_grad()
def score_images_against_words(
    model,
    condition: str,
    img_tokens: torch.Tensor,
    word_choices: list[list[str]],
    vocab: dict[str, int],
    device: str,
) -> torch.Tensor:
    """Score [B, 257, 768] images against per-image candidate word lists -> [B, K] scores."""
    video = img_tokens.unsqueeze(1).to(device=device, dtype=torch.float32)  # [B, 1, 257, 768]
    frame_valid = torch.ones((len(video), 1), dtype=torch.bool, device=device)
    k = len(word_choices[0])

    if condition == "BabyLLaVA-Nursery":
        prefix = model.encode_sensory(video, frame_valid)
        # Score each image's K candidate word IDs via generative log-prob
        out = torch.empty((len(video), k), device=device, dtype=torch.float32)
        for i, choices in enumerate(word_choices):
            q_ids = torch.tensor([vocab[w] for w in choices], device=device, dtype=torch.long)
            p_i = (prefix[0][i : i + 1], prefix[1][i : i + 1])
            out[i] = model.score_words(p_i, q_ids, ())
        return out

    # UnifiedEmbodiedLearner or CLIPGlobal (vision-only, all extra inputs removed)
    if condition in ("V+G+B", "V+G", "V"):
        sensory = model.encode_sensory(video, frame_valid, remove_extras=True)
    else:
        sensory = model.encode_sensory(video, frame_valid)

    unique_words = sorted({w for ch in word_choices for w in ch})
    w_to_idx = {w: idx for idx, w in enumerate(unique_words)}
    w_vecs = encode_single_words(model, unique_words, vocab, device)  # [U, 512]
    all_scores = model.score(sensory, w_vecs)  # [B, U]
    idx_t = torch.tensor([[w_to_idx[w] for w in ch] for ch in word_choices], device=device, dtype=torch.long)
    return all_scores.gather(1, idx_t)


def build_konkle_w2i_trials(
    konkle_items: list[tuple[Path, str]],
    konkle_cats: list[str],
    seed: int = 1,
) -> list[tuple[str, list[int]]]:
    """Build deterministic 1-word -> 4-image Konkle trials (slot 0 is target image).

    Follows Frank et al. (Oct 2026) directionality: given a target word, choose the
    matching image from 1 target + 3 images drawn from 3 distinct distractor categories.
    """
    cat_to_rows: dict[str, list[int]] = {}
    for idx, (_, cat) in enumerate(konkle_items):
        cat_to_rows.setdefault(cat, []).append(idx)
    rng = np.random.default_rng(seed)
    trials: list[tuple[str, list[int]]] = []
    for target_idx, (_, cat) in enumerate(konkle_items):
        pool = [c for c in konkle_cats if c != cat]
        distractor_cats = rng.choice(pool, size=3, replace=False).tolist()
        distractor_imgs = [int(rng.choice(cat_to_rows[d])) for d in distractor_cats]
        trials.append((cat, [target_idx, *distractor_imgs]))
    return trials


@torch.no_grad()
def score_words_against_images(
    model,
    condition: str,
    img_tokens: torch.Tensor,
    word_image_trials: list[tuple[str, list[int]]],
    vocab: dict[str, int],
    device: str,
) -> torch.Tensor:
    """Score 1-word -> K-image trials -> [N_trials, K] tensor (slot 0 is target)."""
    video = img_tokens.unsqueeze(1).to(device=device, dtype=torch.float32)  # [N_imgs, 1, T, 768]
    frame_valid = torch.ones((len(video), 1), dtype=torch.bool, device=device)
    k = len(word_image_trials[0][1])

    if condition == "BabyLLaVA-Nursery":
        # By Bayes rule, P(img | word) \propto P(word | img) across candidate images for fixed word.
        prefix = model.encode_sensory(video, frame_valid)
        needed_by_img: dict[int, set[str]] = {}
        for word, img_idxs in word_image_trials:
            for idx in img_idxs:
                needed_by_img.setdefault(idx, set()).add(word)
        score_lookup: dict[tuple[int, str], float] = {}
        for idx, words in needed_by_img.items():
            word_list = sorted(words)
            q_ids = torch.tensor([vocab[w] for w in word_list], device=device, dtype=torch.long)
            p_i = (prefix[0][idx : idx + 1], prefix[1][idx : idx + 1])
            vals = model.score_words(p_i, q_ids, ()).squeeze(0).cpu().tolist()
            for w, v in zip(word_list, vals):
                score_lookup[(idx, w)] = float(v)
        out = torch.tensor(
            [[score_lookup[(idx, word)] for idx in img_idxs] for word, img_idxs in word_image_trials],
            dtype=torch.float32,
        )
        return out

    if condition in ("V+G+B", "V+G", "V"):
        sensory = model.encode_sensory(video, frame_valid, remove_extras=True)
    else:
        sensory = model.encode_sensory(video, frame_valid)

    unique_words = sorted({word for word, _ in word_image_trials})
    w_to_idx = {w: idx for idx, w in enumerate(unique_words)}
    w_vecs = encode_single_words(model, unique_words, vocab, device)  # [U, 512]
    all_scores = model.score(sensory, w_vecs).cpu()  # [N_imgs, U]

    word_idxs = torch.tensor([w_to_idx[w] for w, _ in word_image_trials], dtype=torch.long)
    img_idxs = torch.tensor([idxs for _, idxs in word_image_trials], dtype=torch.long)  # [N_trials, K]
    return all_scores[img_idxs, word_idxs.unsqueeze(1).expand(-1, k)]


@torch.no_grad()
def score_konkle_both_directions(
    model,
    condition: str,
    konkle_embs: torch.Tensor,
    konkle_choices: list[list[str]],
    konkle_w2i_trials: list[tuple[str, list[int]]],
    vocab: dict[str, int],
    device: str,
) -> dict[str, float]:
    """Evaluate gaze-free Konkle transfer in both 1-image->4-word and 1-word->4-image directions."""
    i2w_scores = score_images_against_words(model, condition, konkle_embs, konkle_choices, vocab, device).cpu().numpy()
    w2i_scores = score_words_against_images(model, condition, konkle_embs, konkle_w2i_trials, vocab, device).cpu().numpy()
    i2w_known = np.ones(len(i2w_scores), dtype=bool)
    w2i_known = np.ones(len(w2i_scores), dtype=bool)
    i2w_credits = choice_credits(i2w_scores, i2w_known, correct=0)
    w2i_credits = choice_credits(w2i_scores, w2i_known, correct=0)
    i2w_ties = int(np.sum(np.isclose(i2w_scores, i2w_scores.max(axis=1, keepdims=True), rtol=0, atol=1e-6).sum(axis=1) > 1))
    w2i_ties = int(np.sum(np.isclose(w2i_scores, w2i_scores.max(axis=1, keepdims=True), rtol=0, atol=1e-6).sum(axis=1) > 1))
    return {
        "konkle_acc": float(i2w_credits.mean() * 100.0),
        "konkle_w2i_acc": float(w2i_credits.mean() * 100.0),
        "konkle_i2w_ties": i2w_ties,
        "konkle_w2i_ties": w2i_ties,
    }


@torch.no_grad()
def encode_static_images(model, condition: str, img_tokens: torch.Tensor, device: str) -> torch.Tensor:
    """Extract unit-normalized static visual representation [B, D] with extras removed."""
    video = img_tokens.unsqueeze(1).to(device=device, dtype=torch.float32)
    frame_valid = torch.ones((len(video), 1), dtype=torch.bool, device=device)
    if condition in ("V+G+B", "V+G", "V"):
        tokens, *_ = model.encode_sensory(video, frame_valid, remove_extras=True)
        return F.normalize(tokens[:, 0, :], dim=-1)
    if condition == "CLIP-Global":
        return F.normalize(model.encode_sensory(video, frame_valid), dim=-1)
    # BabyLLaVANursery
    prefix, _ = model.encode_sensory(video, frame_valid)
    return F.normalize(prefix.mean(dim=1), dim=-1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, default=Path("outputs/runs/unified_u3_curves"))
    parser.add_argument("--generator-json", type=Path, default=Path("outputs/speech/child_gaze/generator.json"))
    parser.add_argument("--konkle-root", type=Path, default=Path("outputs/assets/konkle/raw/17-objects"))
    parser.add_argument("--encoder", type=str, default="facebook/dinov2-base")
    parser.add_argument("--hf-cache", type=Path, default=Path("/work/dal503972/phase4_public/models/learner-hf-home"))
    parser.add_argument("--devbench-cache", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/runs/unified_u6_transfer"))
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--konkle-per-cat", type=int, default=5)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.devbench_cache or (args.out_dir / "devbench_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    gen = json.loads(args.generator_json.read_text(encoding="utf-8"))
    nursery_nouns = set(gen["config"]["vocabulary"].keys())
    konkle_cats = sorted(gen["config"]["konkle"]["categories"])

    # 1. Stage Konkle 60-object images (deterministic 5 images/cat, deterministic 4-choice foils)
    #    Keep rng seed=0 untouched for legacy 1-image->4-word trials; use seed=1 for 1-word->4-image.
    konkle_items: list[tuple[Path, str]] = []
    for cat in konkle_cats:
        cat_dir = args.konkle_root / cat
        imgs = sorted([p for p in cat_dir.iterdir() if not p.name.startswith("._") and p.suffix.lower() in (".jpg", ".jpeg", ".png")])
        for p in imgs[: args.konkle_per_cat]:
            konkle_items.append((p, cat))

    rng = np.random.default_rng(0)
    konkle_choices: list[list[str]] = []
    for _, cat in konkle_items:
        pool = [c for c in konkle_cats if c != cat]
        foils = rng.choice(pool, size=3, replace=False).tolist()
        konkle_choices.append([cat, *foils])
    konkle_w2i_trials = build_konkle_w2i_trials(konkle_items, konkle_cats, seed=1)

    # 2. Download & parse DevBench LWL (matching trials) + human.csv
    lwl_man_path = download_cached(f"{DEVBENCH_RAW}/assets/lex-lwl/manifest.csv", cache_dir / "lwl_manifest.csv")
    lwl_hum_path = download_cached(f"{DEVBENCH_RAW}/evals/lex-lwl/human.csv", cache_dir / "lwl_human.csv")
    lwl_rows = list(csv.DictReader(io.StringIO(lwl_man_path.read_text(encoding="utf-8-sig"))))
    hum_rows = list(csv.DictReader(io.StringIO(lwl_hum_path.read_text(encoding="utf-8-sig"))))

    hum_by_trial: dict[int, list[float]] = {}
    for r in hum_rows:
        hum_by_trial.setdefault(int(r["trial"]), []).append(float(r["prop"]))
    hum_mean_by_trial = {t: float(np.mean(vs)) for t, vs in hum_by_trial.items()}

    lwl_matched = []
    for idx, r in enumerate(lwl_rows, start=1):
        target = norm_word(r["text1"], nursery_nouns)
        if target is None:
            continue
        p1 = download_cached(f"{DEVBENCH_RAW}/assets/lex-lwl/{urllib.parse.quote(r['image1'])}", cache_dir / "lwl_imgs" / r["image1"], binary=True)
        p2 = download_cached(f"{DEVBENCH_RAW}/assets/lex-lwl/{urllib.parse.quote(r['image2'])}", cache_dir / "lwl_imgs" / r["image2"], binary=True)
        lwl_matched.append({
            "trial_id": idx,
            "target": target,
            "img1": p1,
            "img2": p2,
            "human_prop": hum_mean_by_trial.get(idx),
        })

    # 3. Download & parse DevBench THINGS manifest + spose_similarity.mat
    things_man_path = download_cached(f"{DEVBENCH_RAW}/assets/sem-things/manifest.csv", cache_dir / "things_manifest.csv")
    things_mat_path = download_cached(THINGS_MAT_URL, cache_dir / "spose_similarity.mat", binary=True)
    things_rows = list(csv.DictReader(io.StringIO(things_man_path.read_text(encoding="utf-8-sig"))))
    spose_sim = scipy.io.loadmat(str(things_mat_path))["spose_sim"]

    things_indices: list[int] = []
    things_words: list[str] = []
    seen_nursery = set()
    for i, r in enumerate(things_rows):
        col = [k for k in r.keys() if "text1" in k][0]
        nw = norm_word(r[col], nursery_nouns)
        if nw is not None and nw not in seen_nursery:
            seen_nursery.add(nw)
            things_indices.append(i)
            things_words.append(nw)

    # Visual THINGS subset: Konkle categories that also appear in THINGS
    things_word_to_mat_idx = {w: idx for w, idx in zip(things_words, things_indices)}
    vis_things_cats = [c for c in konkle_cats if c in things_word_to_mat_idx]
    vis_things_mat_idx = [things_word_to_mat_idx[c] for c in vis_things_cats]

    # 4. Embed all Konkle + LWL images once with frozen backbone
    cache_name = "dinov2_eval_cache.pt" if args.encoder == "facebook/dinov2-base" else "babyview_eval_cache.pt"
    emb_cache_path = args.out_dir / cache_name
    if emb_cache_path.exists():
        cached = torch.load(emb_cache_path, map_location="cpu", weights_only=True)
        konkle_embs = cached["konkle_embs"]
        lwl_img1_embs = cached["lwl_img1_embs"]
        lwl_img2_embs = cached["lwl_img2_embs"]
    else:
        all_paths = [p for p, _ in konkle_items] + [m["img1"] for m in lwl_matched] + [m["img2"] for m in lwl_matched]
        all_embs = embed_images(all_paths, args.encoder, args.hf_cache, args.device)
        n_k = len(konkle_items)
        n_l = len(lwl_matched)
        konkle_embs = all_embs[:n_k]
        lwl_img1_embs = all_embs[n_k : n_k + n_l]
        lwl_img2_embs = all_embs[n_k + n_l :]
        torch.save(
            {"konkle_embs": konkle_embs, "lwl_img1_embs": lwl_img1_embs, "lwl_img2_embs": lwl_img2_embs},
            emb_cache_path,
        )

    # Upper-triangle indices for THINGS RSA
    tri_lex = np.triu_indices(len(things_words), k=1)
    human_lex_sim = spose_sim[np.ix_(things_indices, things_indices)][tri_lex]
    tri_vis = np.triu_indices(len(vis_things_cats), k=1)
    human_vis_sim = spose_sim[np.ix_(vis_things_mat_idx, vis_things_mat_idx)][tri_vis]

    # Build exact U2 n630 vocabulary once
    protocol = json.loads((STUDY / "protocol.json").read_text(encoding="utf-8"))
    subset = step9_subset(protocol, 630)
    u2_rows = training_rows(U2_FROZEN, subset)
    vocab = _upstream_module("train").build_vocab(u2_rows.text, min_freq=1)

    # 5. Evaluate all 25 locked U3 n630 checkpoints
    seed_rows = []
    for cond in CONDITIONS:
        for seed in SEEDS:
            ckpt_path = args.runs_root / cond / "n630" / f"seed{seed}" / "best.pt"
            model, _ckpt = load_checkpoint(ckpt_path, args.device)
            assert len(vocab) + 2 == model.language.word.num_embeddings, (
                f"Vocab size mismatch for {ckpt_path}: {len(vocab) + 2} vs {model.language.word.num_embeddings}"
            )

            # Konkle 4-choice in both directions (legacy 1-image->4-words + Frank et al. 1-word->4-images)
            k_res = score_konkle_both_directions(
                model, cond, konkle_embs, konkle_choices, konkle_w2i_trials, vocab, args.device
            )
            k_acc = k_res["konkle_acc"]
            k_w2i_acc = k_res["konkle_w2i_acc"]

            # DevBench LWL 2-choice (target vs distractor)
            lwl_choices = [[m["target"]] for m in lwl_matched]
            s1 = score_images_against_words(model, cond, lwl_img1_embs, lwl_choices, vocab, args.device).squeeze(1)
            s2 = score_images_against_words(model, cond, lwl_img2_embs, lwl_choices, vocab, args.device).squeeze(1)
            lwl_acc = float((s1 > s2).float().mean().item() * 100.0)
            lwl_probs = torch.softmax(torch.stack([s1, s2], dim=1), dim=1)[:, 0].cpu().numpy()
            hum_props = np.array([m["human_prop"] for m in lwl_matched], dtype=float)
            lwl_human_rho = float(stats.spearmanr(lwl_probs, hum_props).statistic)

            # DevBench THINGS Lexical RSA
            w_vecs = encode_single_words(model, things_words, vocab, args.device).cpu().numpy()
            lex_mat = w_vecs @ w_vecs.T
            things_lex_rho = float(stats.spearmanr(lex_mat[tri_lex], human_lex_sim).statistic)

            # DevBench THINGS Visual-Concept RSA (via Konkle images averaged per category)
            k_vis_vecs = encode_static_images(model, cond, konkle_embs, args.device).cpu().numpy()
            cat_to_rows: dict[str, list[int]] = {}
            for r_i, (_, cat) in enumerate(konkle_items):
                cat_to_rows.setdefault(cat, []).append(r_i)
            vis_proto = []
            for cat in vis_things_cats:
                v = k_vis_vecs[cat_to_rows[cat]].mean(axis=0)
                vis_proto.append(v / max(np.linalg.norm(v), 1e-12))
            vis_proto_arr = np.stack(vis_proto, axis=0)
            vis_mat = vis_proto_arr @ vis_proto_arr.T
            things_vis_rho = float(stats.spearmanr(vis_mat[tri_vis], human_vis_sim).statistic)

            seed_rows.append({
                "condition": cond,
                "seed": seed,
                "konkle_acc": k_acc,
                "konkle_w2i_acc": k_w2i_acc,
                "konkle_i2w_ties": k_res["konkle_i2w_ties"],
                "konkle_w2i_ties": k_res["konkle_w2i_ties"],
                "lwl_acc": lwl_acc,
                "lwl_human_rho": lwl_human_rho,
                "things_lex_rho": things_lex_rho,
                "things_vis_rho": things_vis_rho,
            })

    # Write CSV
    csv_path = args.out_dir / "u6_devbench_transfer_seeds.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(seed_rows[0].keys()))
        writer.writeheader()
        writer.writerows(seed_rows)

    # Aggregate mean + 95% seed CI
    t_crit = float(stats.t.ppf(0.975, df=len(SEEDS) - 1))
    summary: dict[str, dict] = {
        "counts": {
            "konkle_categories": len(konkle_cats),
            "konkle_trials": len(konkle_items),
            "konkle_w2i_trials": len(konkle_w2i_trials),
            "lwl_trials": len(lwl_matched),
            "lwl_unique_nouns": len({m["target"] for m in lwl_matched}),
            "things_lex_nouns": len(things_words),
            "things_vis_nouns": len(vis_things_cats),
        },
        "konkle_protocol": {
            "konkle_acc": "1-image->4-words (legacy nursery direction, foil rng seed=0, split-credit ties atol=1e-6)",
            "konkle_w2i_acc": "1-word->4-images (Frank et al. Oct 2026 direction, distractor rng seed=1, split-credit ties atol=1e-6)",
            "babyllava_w2i_note": "Scored via log P(word | img) across the 4 candidate images (prior P(word) cancels for a fixed word).",
            "extras_removed": True,
        },
        "conditions": {},
    }
    metrics_keys = ["konkle_acc", "konkle_w2i_acc", "lwl_acc", "lwl_human_rho", "things_lex_rho", "things_vis_rho"]
    for cond in CONDITIONS:
        c_rows = [r for r in seed_rows if r["condition"] == cond]
        summary["conditions"][cond] = {}
        for mk in metrics_keys:
            vals = np.array([r[mk] for r in c_rows], dtype=float)
            sd = float(np.std(vals, ddof=1))
            summary["conditions"][cond][mk] = {
                "mean": float(np.mean(vals)),
                "sd": sd,
                "ci95": float(t_crit * sd / np.sqrt(len(vals))),
            }

    (args.out_dir / "u6_devbench_transfer.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=== COUNTS ===", json.dumps(summary["counts"], indent=2))
    print("\n=== TRANSFER SUMMARY (n630, extras removed, 5 seeds) ===")
    for cond in CONDITIONS:
        c = summary["conditions"][cond]
        print(
            f"  {cond:18s} | Konkle(1i->4w)={c['konkle_acc']['mean']:.1f}±{c['konkle_acc']['ci95']:.1f}% "
            f"(sd={c['konkle_acc']['sd']:.1f}) | "
            f"Konkle(1w->4i)={c['konkle_w2i_acc']['mean']:.1f}±{c['konkle_w2i_acc']['ci95']:.1f}% "
            f"(sd={c['konkle_w2i_acc']['sd']:.1f}) | "
            f"LWL={c['lwl_acc']['mean']:.1f}±{c['lwl_acc']['ci95']:.1f}% (ρ_hum={c['lwl_human_rho']['mean']:+.3f}) | "
            f"THINGS_lex={c['things_lex_rho']['mean']:+.3f} | THINGS_vis={c['things_vis_rho']['mean']:+.3f}"
        )


if __name__ == "__main__":
    main()
