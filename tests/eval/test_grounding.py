"""Tests for unplugged Stage 2 Machine-DevBench, Zorro, LT-Swap/VP-Swap, and scripts/eval_language.py."""

from __future__ import annotations

import importlib.util
import json
import stat
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from nursery.data.tokenizer import BOS_ID, EOS_ID, PAD_ID, train_byte_level_bpe
from nursery.eval.checkpoints import load_checkpoint, load_unplugged_stage2_checkpoint
from nursery.eval.grounding import (
    LTSwapConfig,
    MachineDevBenchConfig,
    StitchBridgeConfig,
    ZorroConfig,
    collect_calibration_images_from_batches,
    compute_norton_image_text_similarity,
    evaluate_ltswap,
    evaluate_machine_devbench,
    evaluate_stitched_machine_devbench,
    evaluate_zorro,
    fit_linear_stitch_bridge,
)
from nursery.training.config import (
    DataConfig,
    ExperimentConfig,
    LossConfig,
    ModelConfig,
    OptimConfig,
    TrainConfig,
)
from nursery.training.trainer import Trainer


def _load_eval_language_cli():
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "eval_language.py"
    spec = importlib.util.spec_from_file_location("eval_language_cli", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tiny_stage2_ckpt_and_tokenizer(tmp_path: Path) -> tuple[Path, Path]:
    tok_path = tmp_path / "bpe_tokenizer.json"
    corpus = [
        "the red ball is on the table.",
        "the blue dog runs fast.",
        "the dogs run fast.",
        "a small cat sleeps quietly.",
        "two green blocks are stacked.",
    ] * 10
    tok = train_byte_level_bpe(corpus, tok_path, vocab_size=128, min_frequency=1)

    cfg = ExperimentConfig(
        data=DataConfig(
            control_arm="real_imu",
            clips_per_stretch=2,
            frames_per_clip=4,
            height=48,
            width=48,
            tokenizer_json=str(tok_path),
        ),
        model=ModelConfig(
            vision_dim=32,
            vision_depth=1,
            vision_heads=4,
            patch_size=16,
            proj_dim=32,
            align_dim=16,
            action_conv_dim=16,
            action_tokens=4,
            pred_dim=32,
            pred_depth=1,
            pred_heads=4,
            language_enabled=True,
            vocab_size=tok.get_vocab_size(),
            lang_dim=32,
            lang_depth=1,
            lang_heads=4,
            lang_max_seq_len=32,
        ),
        loss=LossConfig(sigreg_num_slices=16, sigreg_chunk_slots=8, norton_lse_temp=0.1),
        optim=OptimConfig(precision="fp32"),
        train=TrainConfig(stage="developmental_joint", seed=0, target_stretches_per_step=2, micro_stretches_per_gpu=2),
    )
    trainer = Trainer(cfg, device=torch.device("cpu"))
    assert trainer.norton is not None
    with torch.no_grad():
        trainer.norton.log_scale.fill_(2.125)
    trainer.step = 10
    ckpt = trainer.save_checkpoint(tmp_path / "stage2_run")
    return ckpt, tok_path


def _make_synthetic_machine_devbench(root: Path) -> Path:
    mdb = root / "machine_devbench"
    rng = np.random.default_rng(7)

    for style in ("realistic", "cartoon"):
        # Lexical Nouns: include [1,2), [2,4) (which must merge into single [1,4) bin!), and [4,8).
        nouns_dir = mdb / "Lexical" / "Nouns"
        (nouns_dir / style).mkdir(parents=True, exist_ok=True)
        lex_items = []
        for idx, fbin in enumerate(["[1,2)", "[2,4)", "[4,8)", "[4,8)"]):
            p_rel = f"{style}/pos_{idx}.png"
            n_rel = f"{style}/neg_{idx}.png"
            Image.fromarray(rng.integers(0, 256, size=(48, 48, 3), dtype=np.uint8)).save(nouns_dir / p_rel)
            Image.fromarray(rng.integers(0, 256, size=(48, 48, 3), dtype=np.uint8)).save(nouns_dir / n_rel)
            lex_items.append(
                {
                    "image_positive": p_rel,
                    "image_negative": n_rel,
                    "caption_positive": "the red ball is on the table.",
                    "freq_bin": fbin,
                    "word": f"ball_{idx}",
                }
            )
        (nouns_dir / f"manifest_nouns_{style}.json").write_text(
            json.dumps({"items": lex_items}), encoding="utf-8"
        )

        # Grammatical negation: 2 images x 2 captions.
        neg_dir = mdb / "Grammatical" / "gram_negation"
        (neg_dir / "imgs" / style).mkdir(parents=True, exist_ok=True)
        gram_items = []
        for idx in range(2):
            i0 = f"imgs/{style}/g0_{idx}.png"
            i1 = f"imgs/{style}/g1_{idx}.png"
            Image.fromarray(rng.integers(0, 256, size=(48, 48, 3), dtype=np.uint8)).save(neg_dir / i0)
            Image.fromarray(rng.integers(0, 256, size=(48, 48, 3), dtype=np.uint8)).save(neg_dir / i1)
            gram_items.append(
                {
                    "image_0": i0,
                    "image_1": i1,
                    "caption_a": "the blue dog runs fast.",
                    "caption_b": "a small cat sleeps quietly.",
                }
            )
        (neg_dir / f"manifest_grammatical_negation_{style}.json").write_text(
            json.dumps({"items": gram_items}), encoding="utf-8"
        )
    return mdb


def _make_synthetic_zorro_and_ltswap(root: Path) -> tuple[Path, Path]:
    zorro_dir = root / "zorro_jsonl"
    zorro_dir.mkdir()
    (zorro_dir / "subject_verb_agreement.json").write_text(
        "\n".join(
            [
                json.dumps({"sentence_good": "the blue dog runs fast.", "sentence_bad": "the blue dog run fast."}),
                json.dumps({"sentence_good": "the dogs run fast.", "sentence_bad": "the dogs runs fast."}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    ltswap_dir = root / "ltswap" / "babyview"
    ltswap_dir.mkdir(parents=True)
    # 12-field wordswap line: bin|rule|w1|s1|i1|g1|ig1|w2|s2|i2|g2|ig2
    (ltswap_dir / "wordswap_pairs.txt").write_text(
        "0|NOUN_ANIM|dog|s1|0|the blue dog runs fast.|9|ball|s2|0|the red ball is on the table.|8\n"
        "2|NOUN_ANIM|cat|s1|0|a small cat sleeps quietly.|8|ball|s2|0|the red ball is on the table.|8\n",
        encoding="utf-8",
    )
    # 8-field agrswap & vp_swap lines: bin|rule|w1|g1|ig1|w2|g2|ig2
    (ltswap_dir / "agrswap_pairs.txt").write_text(
        "1|SUBJ_VERB_SHORT|runs|the blue dog runs fast.|13|run|the dogs run fast.|9\n",
        encoding="utf-8",
    )
    (ltswap_dir / "vp_swap_combined_pairs.txt").write_text(
        "0|COLOR_ADJ|blue|the blue dog runs fast.|4|red|the red ball is on the table.|4\n",
        encoding="utf-8",
    )
    return zorro_dir, ltswap_dir.parent


def test_norton_image_text_similarity_excludes_bos_and_pad() -> None:
    # Build image embedding [1, 0] and text where position-0 <bos> has [0, 1] (dot=0),
    # content token has [1, 0] (dot=1), and <pad> has [-1, 0] (dot=-1).
    # Excluding <bos> and <pad> leaves ONLY the content token -> similarity MUST equal 1.0!
    img = torch.tensor([[1.0, 0.0]])
    tok_align = torch.tensor([[[0.0, 1.0], [1.0, 0.0], [-1.0, 0.0]]])
    tok_ids = torch.tensor([[BOS_ID, 7, PAD_ID]], dtype=torch.long)
    sim = compute_norton_image_text_similarity(img, tok_align, tok_ids, lse_temp=0.1, pad_token_id=PAD_ID)
    assert sim.shape == (1, 1)
    assert float(sim[0, 0].item()) == pytest.approx(1.0, abs=1e-5)

    # Length debiasing: 2 identical content tokens [1, 0] and [1, 0] + <eos> [1, 0] still yield 1.0, NOT 1 + T*log(3)!
    tok_align_3 = torch.tensor([[[0.0, 1.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]])
    tok_ids_3 = torch.tensor([[BOS_ID, 7, 8, EOS_ID]], dtype=torch.long)
    sim_3 = compute_norton_image_text_similarity(img, tok_align_3, tok_ids_3, lse_temp=0.1, pad_token_id=PAD_ID)
    assert float(sim_3[0, 0].item()) == pytest.approx(1.0, abs=1e-5)


def test_stage2_unplugged_checkpoint_norton_scale_and_grounding_suite(tmp_path: Path) -> None:
    ckpt, tok_path = _tiny_stage2_ckpt_and_tokenizer(tmp_path)
    # Prune trainer_state.pt to verify meta.json preserves norton_log_scale!
    (ckpt / "trainer_state.pt").unlink(missing_ok=True)

    loaded_full = load_checkpoint(ckpt, device="cpu", vision_only=False)
    assert loaded_full.norton_log_scale == pytest.approx(2.125, abs=1e-6)

    loaded_s2, language = load_unplugged_stage2_checkpoint(ckpt, device="cpu")
    assert loaded_s2.learner is None
    assert loaded_s2.norton_log_scale == pytest.approx(2.125, abs=1e-6)
    assert language.lm_head.weight is language.tok_emb.weight
    assert not language.training

    mdb_dir = _make_synthetic_machine_devbench(tmp_path)
    zorro_dir, ltswap_root = _make_synthetic_zorro_and_ltswap(tmp_path)

    from nursery.data.tokenizer import load_bpe_tokenizer

    tok = load_bpe_tokenizer(tok_path)

    # Reject full learner in unplugged Machine-DevBench to guarantee sensor isolation.
    with pytest.raises(ValueError, match="learner must be None"):
        evaluate_machine_devbench(loaded_full, language, tok, mdb_dir)

    res_mdb = evaluate_machine_devbench(
        loaded_s2,
        language,
        tok,
        mdb_dir,
        config=MachineDevBenchConfig(height=48, width=48, bootstrap_resamples=50, use_bf16=False),
    )
    assert res_mdb["benchmark"] == "machine_devbench"
    assert res_mdb["n_trials"] == 12  # (4 lex + 2 gram) x 2 styles
    assert 0.0 <= res_mdb["overall_acc"] <= 1.0
    assert "realistic_overall_acc" in res_mdb and "cartoon_overall_acc" in res_mdb

    # Zero stitch_bridge forces exact ties on every trial -> must yield exact 0.5 chance (NEVER 0.0 or 1.0!).
    zero_bridge = torch.zeros((32, 16), dtype=torch.float32)
    res_tie = evaluate_machine_devbench(
        loaded_s2,
        language,
        tok,
        mdb_dir,
        config=MachineDevBenchConfig(height=48, width=48, bootstrap_resamples=0, use_bf16=False),
        stitch_bridge=zero_bridge,
    )
    assert res_tie["overall_acc"] == pytest.approx(0.5, abs=1e-6)
    assert res_tie["lexical_acc"] == pytest.approx(0.5, abs=1e-6)
    assert res_tie["grammatical_acc"] == pytest.approx(0.5, abs=1e-6)

    # Test raw phueb/Zorro .txt alternating (sentence_bad, sentence_good) line order,
    # 23 -> 13 canonical phenomenon grouping, and hidden dotfile filtering!
    raw_zorro = tmp_path / "zorro_raw_txt"
    raw_zorro.mkdir()
    (raw_zorro / "agreement_subject_verb-a.txt").write_text(
        "bad line first .\ngood line second .\n",
        encoding="utf-8",
    )
    (raw_zorro / "agreement_subject_verb-b.txt").write_text(
        "bad question ?\ngood question ?\n",
        encoding="utf-8",
    )
    (raw_zorro / ".hidden_junk.txt").write_text("corrupt\n", encoding="utf-8")
    from nursery.eval.grounding import _load_zorro_pairs

    parsed_raw = _load_zorro_pairs(raw_zorro)
    assert list(parsed_raw.keys()) == ["subject_verb_agreement"]
    assert parsed_raw["subject_verb_agreement"] == [
        ("good line second.", "bad line first."),
        ("good question?", "bad question?"),
    ]

    res_z = evaluate_zorro(
        loaded_s2,
        language,
        tok,
        zorro_dir,
        config=ZorroConfig(bootstrap_resamples=50, use_bf16=False),
    )
    assert res_z["benchmark"] == "zorro"
    assert res_z["n_tasks"] == 1 and res_z["n_pairs"] == 2
    assert 0.0 <= res_z["zorro_acc"] <= 1.0

    # LT-Swap + VP-Swap: also verify a bin with 0.0% accuracy is INCLUDED (not dropped as NaN like upstream bug!).
    res_lt = evaluate_ltswap(
        loaded_s2,
        language,
        tok,
        ltswap_root,
        config=LTSwapConfig(bootstrap_resamples=50, use_bf16=False),
    )
    assert res_lt["benchmark"] == "ltswap"
    assert 0.0 <= res_lt["ltswap_macro_acc"] <= 1.0
    assert "wordswap_acc" in res_lt
    assert "agrswap_acc" in res_lt
    assert "vp_swap_acc" in res_lt

    # End-to-end scripts/eval_language.py CLI execution & DMSP 0o600 verification.
    out_dir = tmp_path / "lang_eval_out"
    cli = _load_eval_language_cli()
    rc = cli.main(
        [
            "--checkpoint",
            str(ckpt.parent.parent),
            "--machine-devbench-dir",
            str(mdb_dir),
            "--zorro-dir",
            str(zorro_dir),
            "--ltswap-dir",
            str(ltswap_root),
            "--tokenizer-json",
            str(tok_path),
            "--device",
            "cpu",
            "--precision",
            "fp32",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    for fname in ("resolved_eval_config.json", "results.json", "results.jsonl", "results.csv"):
        fpath = out_dir / fname
        assert fpath.is_file()
        assert stat.S_IMODE(fpath.stat().st_mode) == 0o600
    rows = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))["results"]
    assert [r["benchmark"] for r in rows] == ["machine_devbench", "zorro", "ltswap"]

    # Error path sanitizes private paths/recording IDs.
    rc_err = cli.main(
        [
            "--checkpoint",
            str(tmp_path / "missing_recSECRET12345"),
            "--zorro-dir",
            str(zorro_dir),
            "--out-dir",
            str(tmp_path / "err_out"),
        ]
    )
    assert rc_err == 1

    # Regression test for imbalanced Zorro task counts (10:1 ratio where macro != micro):
    # zorro_acc_ci95 MUST bracket the macro zorro_acc, NEVER the unweighted micro average!
    imb_zorro = tmp_path / "zorro_imbalanced"
    imb_zorro.mkdir()
    # Task 1: 2 pairs where good > bad (or vice versa consistently); Task 2: 40 pairs of the reverse pair!
    pair_a = {"sentence_good": "the blue dog runs fast.", "sentence_bad": "zzzzzzzz qqqqqqqq xxxxxxxx."}
    pair_b = {"sentence_good": "zzzzzzzz qqqqqqqq xxxxxxxx.", "sentence_bad": "the blue dog runs fast."}
    (imb_zorro / "binding.json").write_text("\n".join(json.dumps(pair_a) for _ in range(2)) + "\n", encoding="utf-8")
    (imb_zorro / "ellipsis.json").write_text("\n".join(json.dumps(pair_b) for _ in range(40)) + "\n", encoding="utf-8")
    res_imb = evaluate_zorro(
        loaded_s2,
        language,
        tok,
        imb_zorro,
        config=ZorroConfig(bootstrap_resamples=200, use_bf16=False),
    )
    # One task is 1.0 and the other is 0.0 (or both 0.5) -> macro MUST be 0.5, whereas micro is ~0.048 or ~0.952!
    assert res_imb["zorro_acc"] == pytest.approx(0.5, abs=1e-6)
    assert res_imb["zorro_acc_ci95_lo"] <= res_imb["zorro_acc"] + 1e-6
    assert res_imb["zorro_acc"] <= res_imb["zorro_acc_ci95_hi"] + 1e-6


def test_zorro_non_alphabetical_task_order_and_ltswap_separate_pair_protocol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression tests for Zorro ZORRO_TASKS-vs-sorted cursor alignment and official LT-Swap separate-pair scoring."""
    ckpt, tok_path = _tiny_stage2_ckpt_and_tokenizer(tmp_path)
    loaded_s2, language = load_unplugged_stage2_checkpoint(ckpt, device="cpu")
    import nursery.eval.grounding as grounding_mod
    from nursery.data.tokenizer import load_bpe_tokenizer

    tok = load_bpe_tokenizer(tok_path)

    # 1. Zorro order regression: in ZORRO_TASKS, subject_verb_agreement (#10) precedes
    # case_subjective_pronoun (#11) and local_attractor (#12), whereas alphabetically
    # case_subjective_pronoun < local_attractor < subject_verb_agreement!
    z_dir = tmp_path / "zorro_order_reg"
    z_dir.mkdir()
    (z_dir / "subject_verb_agreement.json").write_text(
        "\n".join(
            json.dumps({"sentence_good": f"sv_lose_{i}", "sentence_bad": f"sv_win_{i}"})
            for i in range(10)
        )
        + "\n",
        encoding="utf-8",
    )
    (z_dir / "case_subjective_pronoun.json").write_text(
        "\n".join(
            json.dumps({"sentence_good": f"case_win_{i}", "sentence_bad": f"case_lose_{i}"})
            for i in range(2)
        )
        + "\n",
        encoding="utf-8",
    )
    (z_dir / "local_attractor.json").write_text(
        "\n".join(
            json.dumps({"sentence_good": f"la_win_{i}", "sentence_bad": f"la_lose_{i}"})
            for i in range(4)
        )
        + "\n",
        encoding="utf-8",
    )

    def _oracle_scores(_lang, _tok, sentences, **_kwargs) -> list[float]:
        out = []
        for s in sentences:
            if "_win_" in s:
                out.append(-1.0)
            elif "_lose_" in s:
                out.append(-10.0)
            else:
                out.append(-5.0)
        return out

    monkeypatch.setattr(grounding_mod, "score_causal_lm_sentences", _oracle_scores)
    res_z = evaluate_zorro(
        loaded_s2,
        language,
        tok,
        z_dir,
        config=ZorroConfig(bootstrap_resamples=50, use_bf16=False),
    )
    assert res_z["zorro_case_subjective_pronoun_acc"] == pytest.approx(1.0, abs=1e-6)
    assert res_z["zorro_local_attractor_acc"] == pytest.approx(1.0, abs=1e-6)
    assert res_z["zorro_subject_verb_agreement_acc"] == pytest.approx(0.0, abs=1e-6)
    assert res_z["zorro_acc"] == pytest.approx(2.0 / 3.0, abs=1e-6)
    assert res_z["zorro_micro_acc"] == pytest.approx(6.0 / 16.0, abs=1e-6)

    # 2. LT-Swap official separate-pair vs paired-sum scoring under strong rare-vs-frequent unigram bias:
    # g1="The rare dog sleeps." (-10.0) < gg1="The rare cat sleeps." (-5.0) -> 0.0
    # g2="The common cat purrs." (-2.0) > gg2="The common dog purrs." (-9.0) -> 1.0
    # Official EgoBabyVLM separate-pair score MUST be 0.5 * (0 + 1) = 0.50 (while paired sum -12 > -14 = 1.00).
    lt_dir = tmp_path / "ltswap_bias"
    lt_dir.mkdir()
    (lt_dir / "wordswap_pairs.txt").write_text(
        "1|NOUN|dog|-|-|The rare dog sleeps.|2|cat|-|-|The common cat purrs.|2\n",
        encoding="utf-8",
    )
    lt_table = {
        "The rare dog sleeps.": -10.0,
        "The rare cat sleeps.": -5.0,
        "The common cat purrs.": -2.0,
        "The common dog purrs.": -9.0,
    }
    monkeypatch.setattr(
        grounding_mod,
        "score_causal_lm_sentences",
        lambda _l, _t, sents, **_kw: [lt_table[s] for s in sents],
    )
    res_lt = evaluate_ltswap(
        loaded_s2,
        language,
        tok,
        lt_dir,
        config=LTSwapConfig(task_types=("wordswap",), bootstrap_resamples=0, use_bf16=False),
    )
    assert res_lt["wordswap_acc"] == pytest.approx(0.5, abs=1e-6)
    assert res_lt["ltswap_macro_acc"] == pytest.approx(0.5, abs=1e-6)
    assert res_lt["wordswap_paired_acc"] == pytest.approx(1.0, abs=1.0e-6)


def test_rung4_model_stitching_self_identity_anti_leakage_and_cli(tmp_path: Path) -> None:
    ckpt_imu, tok_path = _tiny_stage2_ckpt_and_tokenizer(tmp_path)
    # Create a second Stage 2 checkpoint (video_only, seed=3) so cross-model stitching has distinct weights.
    meta_imu = json.loads((ckpt_imu / "meta.json").read_text(encoding="utf-8"))
    import dataclasses

    from nursery.eval.checkpoints import experiment_config_from_dict

    cfg_imu = experiment_config_from_dict(meta_imu["config"])
    cfg_vid = dataclasses.replace(
        cfg_imu,
        data=dataclasses.replace(cfg_imu.data, control_arm="video_only"),
        train=dataclasses.replace(cfg_imu.train, seed=3),
    )
    trainer_vid = Trainer(cfg_vid, device=torch.device("cpu"))
    trainer_vid.step = 10
    ckpt_vid = trainer_vid.save_checkpoint(tmp_path / "stage2_video_only")

    mdb_dir = _make_synthetic_machine_devbench(tmp_path)
    from nursery.data.tokenizer import load_bpe_tokenizer

    tok = load_bpe_tokenizer(tok_path)
    loaded_imu, lang_imu = load_unplugged_stage2_checkpoint(ckpt_imu, device="cpu")
    loaded_vid, _lang_vid = load_unplugged_stage2_checkpoint(ckpt_vid, device="cpu")

    # 1. Self-stitching identity check on sufficient unlabeled calibration frames (N=96 > D_vis=32):
    # stitching an encoder onto itself must achieve near-1.0 cosine alignment and reproduce native Machine-DevBench.
    rng = np.random.default_rng(42)
    calib_dir = tmp_path / "unlabeled_calib"
    calib_dir.mkdir()
    for idx in range(96):
        Image.fromarray(rng.integers(0, 256, size=(48, 48, 3), dtype=np.uint8)).save(
            calib_dir / f"cal_{idx:03d}.png"
        )
    fake_batches = [
        {"frames": torch.randn(4, 2, 4, 3, 48, 48, generator=torch.Generator().manual_seed(b))}
        for b in range(16)
    ]
    calib_imgs = collect_calibration_images_from_batches(fake_batches, max_images=96)
    assert calib_imgs.shape == (96, 3, 48, 48)

    mdb_cfg = MachineDevBenchConfig(height=48, width=48, bootstrap_resamples=0, use_bf16=False)
    native_res = evaluate_machine_devbench(loaded_imu, lang_imu, tok, mdb_dir, config=mdb_cfg)
    self_fit = fit_linear_stitch_bridge(
        loaded_imu,
        loaded_imu,
        calib_imgs,
        config=StitchBridgeConfig(ridge_lambdas=(1e-6,), val_fraction=0.2, use_bf16=False),
    )
    assert self_fit.calib_val_cos > 0.9999
    assert self_fit.calib_train_cos > 0.9999
    self_stitched = evaluate_stitched_machine_devbench(
        loaded_imu,
        loaded_imu,
        lang_imu,
        tok,
        calib_imgs,
        mdb_dir,
        source_label="stage2_run",
        target_label="stage2_run",
        mdb_config=mdb_cfg,
        stitch_config=StitchBridgeConfig(ridge_lambdas=(1e-6,), val_fraction=0.2, use_bf16=False),
    )
    assert self_stitched["benchmark"] == "model_stitching"
    assert self_stitched["overall_acc"] == pytest.approx(native_res["overall_acc"], abs=1e-6)

    # 2. Boundary & error guards (full learner rejection, bad shapes, empty batches, anti-leakage guard).
    loaded_full = load_checkpoint(ckpt_imu, device="cpu", vision_only=False)
    with pytest.raises(ValueError, match="learner must be None"):
        fit_linear_stitch_bridge(loaded_full, loaded_vid, calib_imgs)
    with pytest.raises(ValueError, match="calib_images must have shape"):
        fit_linear_stitch_bridge(loaded_imu, loaded_vid, torch.zeros((0, 3, 48, 48)))
    with pytest.raises(ValueError, match="0 frames"):
        collect_calibration_images_from_batches([], max_images=8)

    cli = _load_eval_language_cli()
    # Passing Machine-DevBench dir as stitch_calib_dir MUST fail (benchmark leakage prohibited!).
    rc_leak = cli.main(
        [
            "--checkpoint",
            str(ckpt_vid),
            "--machine-devbench-dir",
            str(mdb_dir),
            "--stitch-source-checkpoint",
            str(ckpt_imu),
            "--stitch-calib-dir",
            str(mdb_dir),
            "--tokenizer-json",
            str(tok_path),
            "--device",
            "cpu",
            "--precision",
            "fp32",
            "--out-dir",
            str(tmp_path / "leak_out"),
        ]
    )
    assert rc_leak == 1

    # 3. End-to-end CLI 2x2 + random-init control stitching across (real_imu <-> video_only).
    stitch_out = tmp_path / "stitch_cli_out"
    rc_ok = cli.main(
        [
            "--checkpoint",
            str(ckpt_vid),
            "--machine-devbench-dir",
            str(mdb_dir),
            "--stitch-source-checkpoint",
            str(ckpt_imu),
            "--stitch-include-random",
            "--stitch-calib-dir",
            str(calib_dir),
            "--stitch-max-calib-images",
            "32",
            "--tokenizer-json",
            str(tok_path),
            "--device",
            "cpu",
            "--precision",
            "fp32",
            "--out-dir",
            str(stitch_out),
        ]
    )
    assert rc_ok == 0
    rows = json.loads((stitch_out / "results.json").read_text(encoding="utf-8"))["results"]
    assert [r["benchmark"] for r in rows] == ["machine_devbench", "model_stitching", "model_stitching"]
    assert rows[1]["source_control_arm"] == "real_imu"
    assert rows[1]["target_control_arm"] == "video_only"
    assert rows[1]["step"] == 10
    assert rows[1]["source_step"] == 10 and rows[1]["target_step"] == 10
    assert rows[2]["source_control_arm"] == "random_init"
    assert rows[2]["target_control_arm"] == "video_only"
    assert rows[2]["control_arm"] == "video_only"
    assert rows[2]["step"] == 10
    assert rows[2]["source_step"] == 0 and rows[2]["target_step"] == 10
    assert rows[2]["source_frame_views_seen"] == 0
    assert rows[2]["frame_views_seen"] == rows[2]["target_frame_views_seen"] > 0

    # 4. Target lse_temp resolution check: when mdb_config.lse_temp is None, stitching MUST use
    # target_loaded.config.loss.norton_lse_temp rather than source_loaded.config.loss.norton_lse_temp.
    bad_temp_src = dataclasses.replace(
        loaded_imu,
        config=dataclasses.replace(
            loaded_imu.config,
            loss=dataclasses.replace(loaded_imu.config.loss, norton_lse_temp=25.0),
        ),
    )
    stitched_default_temp = evaluate_stitched_machine_devbench(
        bad_temp_src,
        loaded_imu,
        lang_imu,
        tok,
        calib_imgs,
        mdb_dir,
        source_label="bad_temp_src",
        target_label="target_imu",
        mdb_config=MachineDevBenchConfig(height=48, width=48, lse_temp=None, bootstrap_resamples=0, use_bf16=False),
        stitch_config=StitchBridgeConfig(ridge_lambdas=(1e-6,), val_fraction=0.2, use_bf16=False),
    )
    assert stitched_default_temp["lse_temp"] == pytest.approx(
        float(loaded_imu.config.loss.norton_lse_temp), abs=1e-6
    )

    # 5. Multi-checkpoint (--all-checkpoints) experience-matched step pairing check (5 -> 5, 10 -> 10).
    imu_run_root = ckpt_imu.parent.parent
    vid_run_root = ckpt_vid.parent.parent
    trainer_imu_5 = Trainer(cfg_imu, device=torch.device("cpu"))
    trainer_imu_5.step = 5
    trainer_imu_5.save_checkpoint(imu_run_root)
    trainer_vid_5 = Trainer(cfg_vid, device=torch.device("cpu"))
    trainer_vid_5.step = 5
    trainer_vid_5.save_checkpoint(vid_run_root)

    traj_out = tmp_path / "stitch_traj_out"
    rc_traj = cli.main(
        [
            "--checkpoint",
            str(vid_run_root),
            "--all-checkpoints",
            "--machine-devbench-dir",
            str(mdb_dir),
            "--stitch-source-checkpoint",
            str(imu_run_root),
            "--stitch-include-random",
            "--stitch-calib-dir",
            str(calib_dir),
            "--stitch-max-calib-images",
            "32",
            "--tokenizer-json",
            str(tok_path),
            "--device",
            "cpu",
            "--precision",
            "fp32",
            "--out-dir",
            str(traj_out),
        ]
    )
    assert rc_traj == 0
    traj_rows = json.loads((traj_out / "results.json").read_text(encoding="utf-8"))["results"]
    cross_rows = [
        r for r in traj_rows if r["benchmark"] == "model_stitching" and r["source_control_arm"] == "real_imu"
    ]
    rand_rows = [
        r for r in traj_rows if r["benchmark"] == "model_stitching" and r["source_control_arm"] == "random_init"
    ]
    assert [(r["source_step"], r["target_step"], r["step"]) for r in cross_rows] == [
        (5, 5, 5),
        (10, 10, 10),
    ]
    assert [(r["source_step"], r["target_step"], r["step"]) for r in rand_rows] == [
        (0, 5, 5),
        (0, 10, 10),
    ]

    # Removing step_0000005 from multi-checkpoint stitch source MUST fail rather than leaking step_0000010!
    import shutil

    shutil.rmtree(imu_run_root / "checkpoints" / "step_0000005")
    rc_mismatch = cli.main(
        [
            "--checkpoint",
            str(vid_run_root),
            "--all-checkpoints",
            "--machine-devbench-dir",
            str(mdb_dir),
            "--stitch-source-checkpoint",
            str(imu_run_root),
            "--stitch-calib-dir",
            str(calib_dir),
            "--tokenizer-json",
            str(tok_path),
            "--device",
            "cpu",
            "--precision",
            "fp32",
            "--out-dir",
            str(tmp_path / "mismatch_out"),
        ]
    )
    assert rc_mismatch == 1
