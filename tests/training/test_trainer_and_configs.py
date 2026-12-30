"""Tests for YAML configs, schedules, end-to-end Trainer steps, and atomic checkpoints."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from nursery.common import REPO
from nursery.data.stretch_dataset import VALID_CONTROL_ARMS
from nursery.training.config import load_experiment_config


def test_all_canonical_yaml_configs_load_and_validate():
    base = load_experiment_config(REPO / "configs" / "base.yaml")
    # Canonical ViT-B, 256x144 portrait, 32 stretches x 8 clips = 256 clips/step.
    assert base.model.vision_dim == 768
    assert base.model.vision_depth == 12
    assert base.model.vision_heads == 12
    assert (base.data.height, base.data.width) == (256, 144)
    assert base.train.target_stretches_per_step == 32
    assert base.data.clips_per_stretch == 8
    assert base.loss.sigreg_num_slices == 1024
    assert base.loss.sadl_mode == "reference_excitation_free_energy"
    assert base.loss.sadl_output_weight == 0.015
    assert base.loss.sadl_bridge_weight == 0.01
    assert base.loss.norton_use_dustbin is True
    assert base.train.checkpoint_every == 2000
    assert base.train.keep_optimizer_states == 1

    s1 = load_experiment_config(REPO / "configs" / "stage1_world_carving.yaml")
    assert s1.train.stage == "world_carving"
    assert not s1.model.language_enabled

    s2 = load_experiment_config(REPO / "configs" / "stage2_joint.yaml")
    assert s2.train.stage == "developmental_joint"
    assert s2.model.language_enabled

    p1 = load_experiment_config(REPO / "configs" / "pilot_pixel_anchor.yaml")
    assert p1.model.use_pixel_anchor and p1.loss.pixel_anchor_weight > 0.0

    p2 = load_experiment_config(REPO / "configs" / "pilot_inverse_game3.yaml")
    assert p2.model.use_inverse_head and p2.loss.inverse_weight > 0.0

    # All 5 control arms validate cleanly via override.
    for arm in VALID_CONTROL_ARMS:
        c = load_experiment_config(
            REPO / "configs" / "stage1_world_carving.yaml",
            overrides={"data": {"control_arm": arm}},
        )
        assert c.data.control_arm == arm

    # Invalid control arm or inconsistent pilot toggle raises ValueError.
    with pytest.raises(ValueError):
        load_experiment_config(
            REPO / "configs" / "stage1_world_carving.yaml",
            overrides={"data": {"control_arm": "bogus_arm"}},
        )
    with pytest.raises(ValueError):
        load_experiment_config(
            REPO / "configs" / "stage1_world_carving.yaml",
            overrides={"loss": {"pixel_anchor_weight": 0.1}},
        )
    with pytest.raises(ValueError):
        load_experiment_config(
            REPO / "configs" / "stage1_world_carving.yaml",
            overrides={"train": {"checkpoint_every": 0}},
        )
    with pytest.raises(ValueError):
        load_experiment_config(
            REPO / "configs" / "stage1_world_carving.yaml",
            overrides={"train": {"keep_optimizer_states": -1}},
        )


def _synthetic_batch_stream(
    bsz: int = 2,
    m_clips: int = 2,
    k_frames: int = 3,
    height: int = 48,
    width: int = 32,
    u_max: int = 4,
    seq_len: int = 8,
    vocab: int = 128,
) -> Iterator[dict[str, Any]]:
    import torch

    step = 0
    while True:
        g = torch.Generator().manual_seed(100 + step)
        utt_valid = torch.ones(bsz, u_max, dtype=torch.bool)
        if bsz > 1:
            utt_valid[-1] = False  # Always include a silent stretch in batch!
        utt_tokens = torch.randint(1, vocab, (bsz, u_max, seq_len), generator=g)
        utt_tokens[:, :, -2:] = 0
        yield {
            "frames": torch.randn(bsz, m_clips, k_frames, 3, height, width, generator=g),
            "action": torch.randn(bsz, m_clips, 9, 120, generator=g),
            "clip_start_sec": torch.linspace(0.0, 20.0, m_clips).unsqueeze(0).expand(bsz, -1),
            "clip_end_sec": torch.linspace(3.0, 23.0, m_clips).unsqueeze(0).expand(bsz, -1),
            "utt_tokens": utt_tokens,
            "utt_lengths": torch.full((bsz, u_max), seq_len - 2, dtype=torch.long),
            "utt_onset_sec": torch.linspace(5.0, 30.0, u_max).unsqueeze(0).expand(bsz, -1),
            "utt_valid": utt_valid,
            "utt_freq_bucket": torch.tensor([0, 1, 2, 0]).unsqueeze(0).expand(bsz, -1),
        }
        step += 1


def test_trainer_stage1_stage2_pilots_and_checkpoint_roundtrip(tmp_path: Path):
    torch = pytest.importorskip("torch")
    from nursery.training.trainer import (
        Trainer,
        compute_cosine_lr,
        compute_grad_accum_steps,
        compute_track3_ramp,
    )

    assert compute_grad_accum_steps(32, 4, world_size=1) == 8
    assert compute_grad_accum_steps(32, 4, world_size=4) == 2
    assert compute_track3_ramp(0, start_step=0, end_step=100) == 0.0
    assert compute_track3_ramp(50, start_step=0, end_step=100) == 0.5
    assert compute_track3_ramp(150, start_step=0, end_step=100) == 1.0
    assert compute_cosine_lr(0, lr=1e-3, min_lr=1e-5, warmup_steps=10, max_steps=100) == pytest.approx(1e-4)

    tiny_overrides: dict[str, Any] = {
        "data": {"height": 48, "width": 32, "clips_per_stretch": 2, "frames_per_clip": 3},
        "model": {
            "vision_dim": 64,
            "vision_depth": 2,
            "vision_heads": 4,
            "proj_dim": 64,
            "align_dim": 32,
            "pred_dim": 48,
            "pred_depth": 2,
            "pred_heads": 4,
            "action_conv_dim": 32,
            "action_tokens": 4,
            "vocab_size": 128,
            "lang_dim": 64,
            "lang_depth": 2,
            "lang_heads": 4,
            "use_pixel_anchor": True,
            "use_inverse_head": True,
        },
        "loss": {
            "sigreg_num_slices": 32,
            "pixel_anchor_weight": 0.05,
            "inverse_weight": 0.1,
            "norton_ramp_start_step": 0,
            "norton_ramp_end_step": 2,
        },
        "optim": {"precision": "fp32", "warmup_steps": 2, "max_steps": 10},
        "train": {"target_stretches_per_step": 4, "micro_stretches_per_gpu": 2},
    }

    # Stage 1 smoke test with Pilot Check 1 + Pilot Check 2 enabled + grad_accum=2.
    cfg_s1 = load_experiment_config(REPO / "configs" / "stage1_world_carving.yaml", overrides=tiny_overrides)
    tr_s1 = Trainer(cfg_s1, device=torch.device("cpu"))
    assert tr_s1.grad_accum == 2

    # Special/modality learned tokens must be excluded from AdamW weight decay so
    # extra_sensory_type_embed never decays toward zero during v1 training.
    no_decay_ids = {id(p) for g in tr_s1.optimizer.param_groups if g["weight_decay"] == 0.0 for p in g["params"]}
    decay_ids = {id(p) for g in tr_s1.optimizer.param_groups if g["weight_decay"] > 0.0 for p in g["params"]}
    for special_param in (
        tr_s1.raw_model.predictor.mask_token,
        tr_s1.raw_model.predictor.action_type_embed,
        tr_s1.raw_model.predictor.extra_sensory_type_embed,
        tr_s1.raw_model.action_encoder.null_tokens,
    ):
        assert id(special_param) in no_decay_ids
    assert id(tr_s1.raw_model.vision.patch_embed.weight) in decay_ids

    ext_before = tr_s1.raw_model.predictor.extra_sensory_type_embed.detach().clone()
    s1_stats = tr_s1.train_step(_synthetic_batch_stream())
    assert torch.equal(tr_s1.raw_model.predictor.extra_sensory_type_embed.detach(), ext_before)
    assert s1_stats["step"] == 1
    assert s1_stats["clips_this_step"] == 8  # 2 grad_accum * 2 stretches * 2 clips
    assert s1_stats["loss_pixel_anchor"] is not None
    assert s1_stats["loss_inverse"] is not None

    # Stage 2 Developmental Joint smoke test + checkpoint save & exact reload!
    cfg_s2 = load_experiment_config(REPO / "configs" / "stage2_joint.yaml", overrides=tiny_overrides)
    tr_s2 = Trainer(cfg_s2, device=torch.device("cpu"))
    stream = _synthetic_batch_stream()
    stats_step1 = tr_s2.train_step(stream)
    stats_step2 = tr_s2.train_step(stream)
    assert stats_step1["norton_ramp"] == 0.0
    assert stats_step2["norton_ramp"] == 0.5
    assert stats_step2["loss_lm"] is not None and stats_step2["loss_lm"] > 0.0
    assert stats_step2["pilot3_reject_overall"] is not None

    ckpt_dir = tr_s2.save_checkpoint(tmp_path)
    assert (ckpt_dir / "model.safetensors").is_file()
    assert (ckpt_dir / "trainer_state.pt").is_file()
    assert (ckpt_dir / "meta.json").is_file()

    # Load into fresh Trainer and confirm weights, step, and LM weight tying are restored!
    tr_reloaded = Trainer(cfg_s2, device=torch.device("cpu"))
    restored_step = tr_reloaded.load_checkpoint(ckpt_dir)
    assert restored_step == 2
    assert tr_reloaded.raw_model.language is not None
    assert tr_reloaded.raw_model.language.lm_head.weight is tr_reloaded.raw_model.language.tok_emb.weight
    for k, v in tr_s2.raw_model.state_dict().items():
        assert torch.equal(v, tr_reloaded.raw_model.state_dict()[k])

    # Stage 2 uniform causal InfoNCE ablation toggle (norton_use_dustbin: false).
    nodust_overrides = {
        **tiny_overrides,
        "loss": {**tiny_overrides["loss"], "norton_use_dustbin": False, "norton_ramp_end_step": 0},
    }
    cfg_nodust = load_experiment_config(REPO / "configs" / "stage2_joint.yaml", overrides=nodust_overrides)
    tr_nodust = Trainer(cfg_nodust, device=torch.device("cpu"))
    assert tr_nodust.norton is not None and tr_nodust.norton.use_dustbin is False
    nodust_stats = tr_nodust.train_step(_synthetic_batch_stream())
    assert nodust_stats["loss_norton"] is not None and nodust_stats["loss_norton"] > 0.0
    assert nodust_stats["norton_align_mass"] == pytest.approx(1.0)
    assert nodust_stats["pilot3_reject_overall"] == pytest.approx(0.0)

    # Tier-scoped staging path resolution in scripts/train.py.
    from nursery.training.config import DataConfig
    from scripts.train import resolve_staging_data_overrides

    p10 = resolve_staging_data_overrides(tmp_path, "10%")
    p25 = resolve_staging_data_overrides(tmp_path, "25%")
    assert p10["imu_cache_dir"] == p25["imu_cache_dir"] == str(tmp_path / "caches" / "imu_200hz")
    assert p10["flow_cache_dir"] == p25["flow_cache_dir"] == str(tmp_path / "caches" / "flow_15hz")
    assert p10["imu_stats_json"] == str(tmp_path / "caches" / "tiers" / "10pct" / "imu_stats.json")
    assert p25["imu_stats_json"] == str(tmp_path / "caches" / "tiers" / "25pct" / "imu_stats.json")
    assert p10["tokenizer_json"] == str(tmp_path / "caches" / "tiers" / "10pct" / "bpe_tokenizer.json")
    assert p25["tokenizer_json"] == str(tmp_path / "caches" / "tiers" / "25pct" / "bpe_tokenizer.json")
    assert p10["freq_buckets_json"] == str(tmp_path / "caches" / "tiers" / "10pct" / "word_freq_buckets.json")
    assert p25["freq_buckets_json"] == str(tmp_path / "caches" / "tiers" / "25pct" / "word_freq_buckets.json")

    # Explicit non-empty YAML data paths are preserved when --staging-root fills unset fields.
    custom_data = DataConfig(tokenizer_json="/custom/tok.json", manifest_path="/custom/manifest.json")
    partial = resolve_staging_data_overrides(tmp_path, "25%", existing_data=custom_data)
    assert "tokenizer_json" not in partial
    assert "manifest_path" not in partial
    assert partial["imu_stats_json"] == str(tmp_path / "caches" / "tiers" / "25pct" / "imu_stats.json")
    # Explicit CLI --manifest override still overrides YAML manifest_path.
    with_cli_manifest = resolve_staging_data_overrides(
        tmp_path, "25%", manifest_override=Path("/cli/manifest.json"), existing_data=custom_data
    )
    assert with_cli_manifest["manifest_path"] == "/cli/manifest.json"


def test_grad_checkpointing_matches_uncheckpointed_gradients():
    torch = pytest.importorskip("torch")
    from nursery.models.action_encoder import ActionEncoderConfig
    from nursery.models.language import LanguageEncoderConfig
    from nursery.models.predictor import PredictorConfig
    from nursery.models.vision import VisionEncoderConfig
    from nursery.models.world_learner import EmbodiedWorldLearner, WorldLearnerConfig

    def _build(ckpt: bool) -> EmbodiedWorldLearner:
        cfg = WorldLearnerConfig(
            vision=VisionEncoderConfig(
                embed_dim=64, depth=2, num_heads=4, patch_size=16, proj_dim=64, align_dim=32, grad_checkpointing=ckpt
            ),
            action=ActionEncoderConfig(in_channels=9, pred_dim=48, conv_hidden_dim=32, num_tokens=4),
            predictor=PredictorConfig(vision_dim=64, proj_dim=64, pred_dim=48, depth=2, num_heads=4),
            language=LanguageEncoderConfig(
                vocab_size=128, embed_dim=64, depth=2, num_heads=4, align_dim=32, grad_checkpointing=ckpt
            ),
        )
        return EmbodiedWorldLearner(cfg)

    torch.manual_seed(7)
    m_plain = _build(False)
    m_ckpt = _build(True)
    m_ckpt.load_state_dict(m_plain.state_dict())

    batch = next(_synthetic_batch_stream())
    out_plain = m_plain(batch, generator=torch.Generator().manual_seed(11))
    loss_plain = out_plain["loss_game1"] + out_plain["loss_game2"] + out_plain["lm_loss"]
    loss_plain.backward()

    out_ckpt = m_ckpt(batch, generator=torch.Generator().manual_seed(11))
    loss_ckpt = out_ckpt["loss_game1"] + out_ckpt["loss_game2"] + out_ckpt["lm_loss"]
    loss_ckpt.backward()

    assert torch.allclose(loss_plain.detach(), loss_ckpt.detach(), atol=1e-6)
    for (n1, p1), (n2, p2) in zip(m_plain.named_parameters(), m_ckpt.named_parameters()):
        assert n1 == n2
        if p1.grad is None:
            assert p2.grad is None
        else:
            assert p2.grad is not None
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5)


def test_loss_config_norton_max_lookback_none_and_trainer_sadl_sigreg_and_bf16():
    torch = pytest.importorskip("torch")
    from nursery.training.config import LossConfig
    from nursery.training.trainer import Trainer

    # 1. LossConfig(norton_max_lookback_sec=None) validates cleanly.
    lc_none = LossConfig(norton_max_lookback_sec=None)
    assert lc_none.norton_max_lookback_sec is None
    cfg_none = load_experiment_config(
        REPO / "configs" / "stage2_joint.yaml",
        overrides={"loss": {"norton_max_lookback_sec": None}},
    )
    assert cfg_none.loss.norton_max_lookback_sec is None

    tiny_overrides: dict[str, Any] = {
        "data": {"height": 48, "width": 32, "clips_per_stretch": 2, "frames_per_clip": 3},
        "model": {
            "vision_dim": 64,
            "vision_depth": 2,
            "vision_heads": 4,
            "proj_dim": 64,
            "align_dim": 32,
            "pred_dim": 48,
            "pred_depth": 2,
            "pred_heads": 4,
            "action_conv_dim": 32,
            "action_tokens": 4,
            "vocab_size": 128,
            "lang_dim": 64,
            "lang_depth": 2,
            "lang_heads": 4,
        },
        "loss": {
            "sigreg_num_slices": 32,
            "norton_max_lookback_sec": None,
            "norton_ramp_start_step": 0,
            "norton_ramp_end_step": 0,
        },
        "optim": {"precision": "bf16", "warmup_steps": 2, "max_steps": 10},
        "train": {"target_stretches_per_step": 2, "micro_stretches_per_gpu": 2},
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _make_sadl_spy(calls: list[dict[str, Any]], orig_forward: Any) -> Any:
        def _spy_sadl(h: Any, z: Any, **kwargs: Any) -> dict[str, Any]:
            calls.append({"h_shape": tuple(h.shape), "z_shape": tuple(z.shape), **kwargs})
            return orig_forward(h, z, **kwargs)

        return _spy_sadl

    # 2. Trainer passes output_loss + collapse_ref to SADL, and bf16 autocast step runs cleanly.
    for yaml_name in ("stage1_world_carving.yaml", "stage2_joint.yaml"):
        cfg = load_experiment_config(REPO / "configs" / yaml_name, overrides=tiny_overrides)
        tr = Trainer(cfg, device=device)
        tr.use_bf16 = True  # Exercise bf16 autocast even when running on CPU-only hosts.
        if cfg.train.stage == "developmental_joint":
            assert tr.norton is not None and tr.norton.max_lookback_sec is None

        recorded_calls: list[dict[str, Any]] = []
        tr.sadl.forward = _make_sadl_spy(recorded_calls, tr.sadl.forward)  # type: ignore[method-assign]
        stats = tr.train_step(_synthetic_batch_stream())
        assert len(recorded_calls) == 1
        call_kw = recorded_calls[0]
        assert call_kw.get("output_loss") is not None
        assert call_kw.get("collapse_ref") is not None
        expected_ref = tr.sigreg.collapse_reference(torch.empty(call_kw["z_shape"], device=device))
        assert torch.allclose(call_kw["collapse_ref"], expected_ref, atol=1e-6)

        assert stats["loss_total"] is not None and stats["grad_norm"] is not None
        assert stats["loss_sadl"] is not None and stats["loss_sigreg"] is not None
        if cfg.train.stage == "developmental_joint":
            assert stats["loss_lm"] is not None and stats["loss_norton"] is not None


def test_checkpoint_optimizer_pruning_latest_finder_and_auto_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import json

    import numpy as np
    import yaml

    torch = pytest.importorskip("torch")
    from nursery.training.trainer import Trainer, find_latest_resumable_checkpoint
    from scripts.train import _trim_metrics_after_step
    from scripts.train import main as train_main

    tiny_overrides: dict[str, Any] = {
        "data": {"height": 48, "width": 32, "clips_per_stretch": 2, "frames_per_clip": 3, "num_workers": 0},
        "model": {
            "vision_dim": 64,
            "vision_depth": 2,
            "vision_heads": 4,
            "proj_dim": 64,
            "align_dim": 32,
            "pred_dim": 48,
            "pred_depth": 2,
            "pred_heads": 4,
            "action_conv_dim": 32,
            "action_tokens": 4,
        },
        "loss": {"sigreg_num_slices": 32},
        "optim": {"precision": "fp32", "warmup_steps": 2, "max_steps": 6},
        "train": {
            "target_stretches_per_step": 2,
            "micro_stretches_per_gpu": 2,
            "keep_optimizer_states": 1,
        },
    }

    run_dir = tmp_path / "prune_run"
    assert find_latest_resumable_checkpoint(run_dir) is None

    cfg = load_experiment_config(REPO / "configs" / "stage1_world_carving.yaml", overrides=tiny_overrides)
    tr = Trainer(cfg, device=torch.device("cpu"))
    stream = _synthetic_batch_stream()

    tr.train_step(stream)
    ckpt1 = tr.save_checkpoint(run_dir)
    tagged = tr.save_checkpoint(run_dir, tag="anchor")
    # Custom tag starting with "step_" must NOT hijack numeric milestone pruning or latest finder.
    step_tagged = tr.save_checkpoint(run_dir, tag="step_anchor")
    assert find_latest_resumable_checkpoint(run_dir) == ckpt1

    tr.train_step(stream)
    ckpt2 = tr.save_checkpoint(run_dir)
    tr.train_step(stream)
    ckpt3 = tr.save_checkpoint(run_dir)

    # Milestone weights + meta survive everywhere; optimizer state survives only on latest numeric step_* and custom tags.
    for old_ckpt in (ckpt1, ckpt2):
        assert (old_ckpt / "model.safetensors").is_file()
        assert (old_ckpt / "meta.json").is_file()
        assert not (old_ckpt / "trainer_state.pt").exists()
    assert (ckpt3 / "model.safetensors").is_file()
    assert (ckpt3 / "trainer_state.pt").is_file()
    assert (tagged / "trainer_state.pt").is_file()
    assert (step_tagged / "trainer_state.pt").is_file()
    assert find_latest_resumable_checkpoint(run_dir) == ckpt3

    # Numeric >7-digit milestone step_10000000 sorts above step_2000000 (not lexicographically below it).
    tr.step = 2_000_000
    ckpt_2m = tr.save_checkpoint(run_dir)
    tr.step = 10_000_000
    ckpt_10m = tr.save_checkpoint(run_dir)
    assert find_latest_resumable_checkpoint(run_dir) == ckpt_10m
    assert not (ckpt_2m / "trainer_state.pt").exists()
    assert (ckpt_10m / "trainer_state.pt").is_file()
    tr.step = 3

    # Partial/incomplete newer checkpoint directory is ignored by find_latest_resumable_checkpoint.
    partial_dir = run_dir / "checkpoints" / "step_10000001"
    partial_dir.mkdir(parents=True)
    (partial_dir / "model.safetensors.partial").write_bytes(b"incomplete")
    assert find_latest_resumable_checkpoint(run_dir) == ckpt_10m

    # Attempting to resume training from a pruned milestone checkpoint fails explicitly.
    tr_check = Trainer(cfg, device=torch.device("cpu"))
    with pytest.raises(FileNotFoundError, match="Optimizer state missing"):
        tr_check.load_checkpoint(ckpt1)
    assert tr_check.load_checkpoint(ckpt_10m) == 10_000_000

    # Legacy checkpoint without "rng_state" loads cleanly and advances RNG past Step-0 seed.
    legacy_state = torch.load(ckpt_10m / "trainer_state.pt", map_location="cpu", weights_only=True)
    assert "rng_state" in legacy_state
    del legacy_state["rng_state"]
    torch.save(legacy_state, ckpt_10m / "trainer_state.pt")
    torch.manual_seed(cfg.train.seed)
    step0_draw = torch.rand(4)
    tr_legacy = Trainer(cfg, device=torch.device("cpu"))
    assert tr_legacy.load_checkpoint(ckpt_10m) == 10_000_000
    assert not torch.allclose(torch.rand(4), step0_draw)

    # keep_optimizer_states=0 disables pruning completely.
    keep_all_dir = tmp_path / "keep_all"
    cfg_all = load_experiment_config(
        REPO / "configs" / "stage1_world_carving.yaml",
        overrides={**tiny_overrides, "train": {**tiny_overrides["train"], "keep_optimizer_states": 0}},
    )
    tr_all = Trainer(cfg_all, device=torch.device("cpu"))
    tr_all.train_step(stream)
    c_a1 = tr_all.save_checkpoint(keep_all_dir)
    tr_all.train_step(stream)
    c_a2 = tr_all.save_checkpoint(keep_all_dir)
    assert (c_a1 / "trainer_state.pt").is_file() and (c_a2 / "trainer_state.pt").is_file()

    # _trim_metrics_after_step handles missing files, trailing steps, and truncated JSON lines.
    missing_metrics = tmp_path / "nonexistent_metrics.jsonl"
    _trim_metrics_after_step(missing_metrics, 2)
    assert not missing_metrics.exists()

    # End-to-end scripts/train.py --auto-resume with interrupted post-checkpoint metrics.
    staging = tmp_path / "staging"
    (staging / "manifests").mkdir(parents=True)
    (staging / "videos_compact").mkdir(parents=True)
    (staging / "caches" / "imu_200hz").mkdir(parents=True)
    (staging / "caches" / "tiers" / "10pct").mkdir(parents=True)

    for idx in range(2):
        uvid = f"vid_{idx}"
        (staging / "videos_compact" / f"{uvid}.mp4").write_bytes(b"stub")
        np.save(staging / "caches" / "imu_200hz" / f"{uvid}.npy", np.zeros((24000, 9), dtype=np.float32))

    manifest = {
        "recordings": [
            {"unique_video_id": "vid_0", "split": "train", "prefix_tier": "10%", "duration_sec": 120.0},
            {"unique_video_id": "vid_1", "split": "train", "prefix_tier": "10%", "duration_sec": 120.0},
        ]
    }
    (staging / "manifests" / "babyview_nested_prefix_manifest.private.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    monkeypatch.setattr(
        "nursery.data.stretch_dataset.decode_video_timestamps",
        lambda _p, ts, *, height=48, width=32: np.zeros((len(ts), 3, height, width), dtype=np.float32),
    )

    cfg_yaml = tmp_path / "tiny_stage1.yaml"
    cfg_yaml.write_text(
        yaml.safe_dump(
            {
                "base": str((REPO / "configs" / "stage1_world_carving.yaml").resolve()),
                **tiny_overrides,
                "train": {**tiny_overrides["train"], "log_every": 1, "checkpoint_every": 2},
            }
        ),
        encoding="utf-8",
    )
    auto_out = tmp_path / "auto_resume_out"

    # Segment 1: run to step 2 and save checkpoint step_0000002.
    rc1 = train_main(
        [
            "--config",
            str(cfg_yaml),
            "--staging-root",
            str(staging),
            "--control",
            "video_only",
            "--out-dir",
            str(auto_out),
            "--max-steps",
            "2",
            "--auto-resume",
        ]
    )
    assert rc1 == 0
    metrics_file = auto_out / "metrics.jsonl"
    # Simulate an interrupted segment that logged step 3 + corrupt tail before node preemption.
    with metrics_file.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"step": 3, "loss_total": 99.0}) + "\n")
        fh.write('{"step": 4, "truncated_')

    # Segment 2: requeued with --max-steps 4 --auto-resume -> resumes at step 2, trims >2, finishes at 4.
    rc2 = train_main(
        [
            "--config",
            str(cfg_yaml),
            "--staging-root",
            str(staging),
            "--control",
            "video_only",
            "--out-dir",
            str(auto_out),
            "--max-steps",
            "4",
            "--auto-resume",
        ]
    )
    assert rc2 == 0
    logged_steps = [json.loads(line)["step"] for line in metrics_file.read_text(encoding="utf-8").splitlines()]
    assert logged_steps == [1, 2, 3, 4]
    assert not (auto_out / "checkpoints" / "step_0000002" / "trainer_state.pt").exists()
    assert (auto_out / "checkpoints" / "step_0000002" / "model.safetensors").is_file()
    assert (auto_out / "checkpoints" / "step_0000004" / "trainer_state.pt").is_file()


def test_pre_checkpoint_requeue_mid_epoch_sampler_parity_and_private_perms(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    import json
    import os
    import stat

    import numpy as np
    import yaml

    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file as load_safetensors

    from nursery.data.stretch_dataset import BabyViewStretchDataset
    from scripts.train import main as train_main

    staging = tmp_path / "staging_parity"
    (staging / "manifests").mkdir(parents=True)
    (staging / "videos_compact").mkdir(parents=True)
    (staging / "caches" / "imu_200hz").mkdir(parents=True)
    (staging / "caches" / "tiers" / "10pct").mkdir(parents=True)

    # 3 videos x 120s = 6 stretches (with micro_stretches=2, target_stretches=2 -> 3 steps/epoch).
    recs = []
    for idx in range(3):
        uvid = f"vid_{idx}"
        (staging / "videos_compact" / f"{uvid}.mp4").write_bytes(b"stub")
        np.save(staging / "caches" / "imu_200hz" / f"{uvid}.npy", np.zeros((24000, 9), dtype=np.float32))
        recs.append({"unique_video_id": uvid, "split": "train", "prefix_tier": "10%", "duration_sec": 120.0})

    (staging / "manifests" / "babyview_nested_prefix_manifest.private.json").write_text(
        json.dumps({"recordings": recs}), encoding="utf-8"
    )
    monkeypatch.setattr(
        "nursery.data.stretch_dataset.decode_video_timestamps",
        lambda p, ts, *, height=48, width=32: np.full(
            (len(ts), 3, height, width),
            float(int(Path(p).stem.split("_")[-1]) + 1) * 0.1,
            dtype=np.float32,
        ),
    )

    cfg_yaml = tmp_path / "parity_stage1.yaml"
    cfg_yaml.write_text(
        yaml.safe_dump(
            {
                "base": str((REPO / "configs" / "stage1_world_carving.yaml").resolve()),
                "data": {
                    "height": 48,
                    "width": 32,
                    "clips_per_stretch": 2,
                    "frames_per_clip": 3,
                    "num_workers": 0,
                },
                "model": {
                    "vision_dim": 64,
                    "vision_depth": 2,
                    "vision_heads": 4,
                    "proj_dim": 64,
                    "align_dim": 32,
                    "pred_dim": 48,
                    "pred_depth": 2,
                    "pred_heads": 4,
                    "action_conv_dim": 32,
                    "action_tokens": 4,
                },
                "loss": {"sigreg_num_slices": 32},
                "optim": {"precision": "fp32", "warmup_steps": 2, "max_steps": 5},
                "train": {
                    "seed": 17,
                    "target_stretches_per_step": 2,
                    "micro_stretches_per_gpu": 2,
                    "log_every": 1,
                    "checkpoint_every": 2,
                    "keep_optimizer_states": 1,
                },
            }
        ),
        encoding="utf-8",
    )

    # 1. Pre-first-checkpoint requeue (trainer.step == 0): stale steps 1..2 + truncated JSON must be trimmed!
    pre_ckpt_out = tmp_path / "pre_ckpt_requeue"
    pre_ckpt_out.mkdir(parents=True)
    stale_metrics = pre_ckpt_out / "metrics.jsonl"
    stale_metrics.write_text(
        '{"step": 1, "loss_total": 123.0}\n{"step": 2, "truncated_',
        encoding="utf-8",
    )

    prev_umask = os.umask(0o022)
    try:
        rc_pre = train_main(
            [
                "--config",
                str(cfg_yaml),
                "--staging-root",
                str(staging),
                "--control",
                "video_only",
                "--out-dir",
                str(pre_ckpt_out),
                "--max-steps",
                "2",
                "--auto-resume",
            ]
        )
        assert rc_pre == 0
        parsed_pre = [json.loads(line) for line in stale_metrics.read_text(encoding="utf-8").splitlines()]
        assert [r["step"] for r in parsed_pre] == [1, 2]
        assert parsed_pre[0]["loss_total"] != 123.0

        # Verify DMSP #15815 owner-private permissions even under permissive umask 022.
        ckpt_step2 = pre_ckpt_out / "checkpoints" / "step_0000002"
        for priv_dir in (pre_ckpt_out, pre_ckpt_out / "checkpoints", ckpt_step2):
            assert stat.S_IMODE(priv_dir.stat().st_mode) == 0o700
        for priv_file in (
            pre_ckpt_out / "resolved_config.json",
            stale_metrics,
            ckpt_step2 / "model.safetensors",
            ckpt_step2 / "trainer_state.pt",
            ckpt_step2 / "meta.json",
        ):
            assert stat.S_IMODE(priv_file.stat().st_mode) == 0o600
    finally:
        os.umask(prev_umask)

    # 2. Mid-epoch crash at step 2 (2/3 of epoch 0) + --auto-resume to step 5 (2/3 of epoch 1)
    # must visit the exact same (epoch, stretch_index) sequence and produce identical weights
    # as an uninterrupted 5-step run!
    orig_getitem = BabyViewStretchDataset.__getitem__
    visited: list[tuple[int, int]] = []

    def _spy_getitem(self: BabyViewStretchDataset, index: int) -> dict[str, np.ndarray]:
        visited.append((self._current_epoch(), int(index)))
        return orig_getitem(self, index)

    monkeypatch.setattr(BabyViewStretchDataset, "__getitem__", _spy_getitem)

    full_out = tmp_path / "uninterrupted_5steps"
    visited.clear()
    assert (
        train_main(
            [
                "--config",
                str(cfg_yaml),
                "--staging-root",
                str(staging),
                "--control",
                "video_only",
                "--out-dir",
                str(full_out),
                "--max-steps",
                "5",
            ]
        )
        == 0
    )
    full_visited = list(visited)
    assert len(full_visited) == 10  # 5 steps * 2 stretches/step across epoch 0 (6) + epoch 1 (4)
    assert [ep for ep, _ in full_visited] == [0, 0, 0, 0, 0, 0, 1, 1, 1, 1]
    # Epoch 0 and Epoch 1 visit every stretch without intra-epoch duplicates.
    assert len({idx for ep, idx in full_visited if ep == 0}) == 6

    resumed_out = tmp_path / "resumed_mid_epoch_5steps"
    visited.clear()
    assert (
        train_main(
            [
                "--config",
                str(cfg_yaml),
                "--staging-root",
                str(staging),
                "--control",
                "video_only",
                "--out-dir",
                str(resumed_out),
                "--max-steps",
                "2",
                "--auto-resume",
            ]
        )
        == 0
    )
    seg1_visited = list(visited)
    assert len(seg1_visited) == 4  # Mid-epoch stop after 2 of 3 batches in epoch 0!

    visited.clear()
    assert (
        train_main(
            [
                "--config",
                str(cfg_yaml),
                "--staging-root",
                str(staging),
                "--control",
                "video_only",
                "--out-dir",
                str(resumed_out),
                "--max-steps",
                "5",
                "--auto-resume",
            ]
        )
        == 0
    )
    seg2_visited = list(visited)
    assert seg1_visited + seg2_visited == full_visited

    full_sd = load_safetensors(str(full_out / "checkpoints" / "step_0000005" / "model.safetensors"))
    resumed_sd = load_safetensors(str(resumed_out / "checkpoints" / "step_0000005" / "model.safetensors"))
    for k, v in full_sd.items():
        assert torch.allclose(v, resumed_sd[k], atol=1e-6), f"Mismatch after mid-epoch resume in {k}"


def test_trainer_grad_accum_sigreg_scaling_and_counterfactual_telemetry():
    torch = pytest.importorskip("torch")
    from nursery.training.trainer import Trainer

    base_overrides: dict[str, Any] = {
        "data": {"height": 32, "width": 32, "clips_per_stretch": 2, "frames_per_clip": 3},
        "model": {
            "vision_dim": 64,
            "vision_depth": 2,
            "vision_heads": 4,
            "proj_dim": 64,
            "align_dim": 32,
            "pred_dim": 48,
            "pred_depth": 2,
            "pred_heads": 4,
            "action_conv_dim": 32,
            "action_tokens": 4,
        },
        "loss": {"sigreg_num_slices": 32},
        "optim": {"precision": "fp32", "warmup_steps": 2, "max_steps": 4},
    }

    cfg_g1 = load_experiment_config(
        REPO / "configs" / "stage1_world_carving.yaml",
        overrides={**base_overrides, "train": {"target_stretches_per_step": 2, "micro_stretches_per_gpu": 2}},
    )
    cfg_g8 = load_experiment_config(
        REPO / "configs" / "stage1_world_carving.yaml",
        overrides={**base_overrides, "train": {"target_stretches_per_step": 16, "micro_stretches_per_gpu": 2}},
    )
    tr_g1 = Trainer(cfg_g1, device=torch.device("cpu"))
    tr_g8 = Trainer(cfg_g8, device=torch.device("cpu"))
    tr_g8.raw_model.load_state_dict(tr_g1.raw_model.state_dict())
    assert tr_g1.grad_accum == 1
    assert tr_g8.grad_accum == 8

    batch = next(_synthetic_batch_stream(bsz=2, m_clips=2, k_frames=3, height=32, width=32))
    torch.manual_seed(77)
    _, m_g1 = tr_g1.compute_microbatch_loss(batch, step=0)
    torch.manual_seed(77)
    _, m_g8 = tr_g8.compute_microbatch_loss(batch, step=0)

    assert m_g1["loss_sigreg"] is not None and m_g8["loss_sigreg"] is not None
    assert m_g8["loss_sigreg"] == pytest.approx(8.0 * m_g1["loss_sigreg"], rel=1e-5)

    summary = tr_g8.train_step(_synthetic_batch_stream(bsz=2, m_clips=2, k_frames=3, height=32, width=32))
    assert "target_swap_cos" in summary and -1.0 <= summary["target_swap_cos"] <= 1.0
    assert "target_black_cos" in summary and -1.0 <= summary["target_black_cos"] <= 1.0
    assert "target_z_std" in summary and summary["target_z_std"] > 0.0
    assert summary["target_swap_cos"] < 0.90

    # Single-clip batch edge case (bsz=1, m_clips=1) must not crash or emit NaNs.
    cfg_single = load_experiment_config(
        REPO / "configs" / "stage1_world_carving.yaml",
        overrides={
            **base_overrides,
            "data": {**base_overrides["data"], "clips_per_stretch": 1},
            "train": {"target_stretches_per_step": 1, "micro_stretches_per_gpu": 1},
        },
    )
    tr_single = Trainer(cfg_single, device=torch.device("cpu"))
    s_single = tr_single.train_step(_synthetic_batch_stream(bsz=1, m_clips=1, k_frames=2, height=32, width=32))
    assert s_single["target_z_std"] == 0.0
    assert -1.0 <= s_single["target_swap_cos"] <= 1.0
    assert -1.0 <= s_single["target_black_cos"] <= 1.0


def test_stage2_no_dustbin_and_audio_configs_and_auto_resume_collision_guard(tmp_path: Path):
    import json

    s2_nodust = load_experiment_config(REPO / "configs" / "stage2_joint_no_dustbin.yaml")
    assert s2_nodust.train.stage == "developmental_joint"
    assert s2_nodust.model.language_enabled is True
    assert s2_nodust.loss.norton_use_dustbin is False
    assert s2_nodust.train.out_dir != load_experiment_config(REPO / "configs" / "stage2_joint.yaml").train.out_dir

    s2_inv = load_experiment_config(REPO / "configs" / "stage2_joint_inverse_game3.yaml")
    assert s2_inv.train.stage == "developmental_joint"
    assert s2_inv.model.language_enabled is True
    assert s2_inv.model.use_inverse_head is True
    assert s2_inv.loss.inverse_weight > 0.0
    assert s2_inv.train.out_dir != s2_nodust.train.out_dir

    s2_audio = load_experiment_config(REPO / "configs" / "stage2_joint_audio.yaml")
    assert s2_audio.model.audio_enabled is True
    assert s2_audio.data.audio_arm == "real_audio"
    assert s2_audio.loss.audio_to_video_weight > 0.0
    assert s2_audio.loss.video_to_audio_weight > 0.0

    with pytest.raises(ValueError, match="audio_enabled"):
        load_experiment_config(
            REPO / "configs" / "stage2_joint.yaml",
            overrides={"data": {"audio_arm": "real_audio"}},
        )
    # Reject audio_enabled=True when both Game 4 weights are left at 0.0.
    with pytest.raises(ValueError, match="audio_to_video_weight"):
        load_experiment_config(
            REPO / "configs" / "stage2_joint.yaml",
            overrides={"data": {"audio_arm": "real_audio"}, "model": {"audio_enabled": True}},
        )

    from scripts.train import _verify_resume_compatibility

    fake_ckpt = tmp_path / "step_0002000"
    fake_ckpt.mkdir()
    s2_default = load_experiment_config(REPO / "configs" / "stage2_joint.yaml")
    (fake_ckpt / "meta.json").write_text(
        json.dumps({"step": 2000, "config": s2_default.to_dict()}),
        encoding="utf-8",
    )

    # Identical config passes resume verification cleanly.
    _verify_resume_compatibility(s2_default, fake_ckpt)

    # Mismatched norton_use_dustbin, control_arm, or audio_arm raises ValueError immediately!
    with pytest.raises(ValueError, match="norton_use_dustbin"):
        _verify_resume_compatibility(s2_nodust, fake_ckpt)
    with pytest.raises(ValueError, match="audio_arm"):
        _verify_resume_compatibility(s2_audio, fake_ckpt)
    s2_video_only = load_experiment_config(
        REPO / "configs" / "stage2_joint.yaml",
        overrides={"data": {"control_arm": "video_only"}},
    )
    with pytest.raises(ValueError, match="control_arm"):
        _verify_resume_compatibility(s2_video_only, fake_ckpt)
