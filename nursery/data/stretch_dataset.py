"""Contiguous 60-second stretch dataset for Regime A embodied world modeling.

Each sample returns one contiguous 60 s stretch containing:
- ``M = 8`` clips of ``K`` portrait RGB frames (``256 x 144``, zero aspect crop),
- matched ``(M, 9, L_a)`` action/motion strips across all 5 control arms
  (``real_imu``, ``video_only``, ``optical_flow``, ``placebo_noise``, ``time_shift``),
- up to ``U_max = 16`` caregiver utterances (``KCHI``/``CHI`` excluded,
  ``conf >= 0.5``) with onset times, BPE token IDs, and Pilot Check 3 word-
  frequency buckets, gracefully handling silent stretches and transcript-free videos.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
from collections.abc import Callable, Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from nursery.data.audio_cache import AUDIO_NUM_CHANNELS, DEFAULT_AUDIO_HZ
from nursery.data.babyview_transcripts import load_transcripts_by_video
from nursery.data.flow_cache import DEFAULT_FLOW_HZ, FLOW_NUM_CHANNELS
from nursery.data.imu_cache import DEFAULT_IMU_HZ, IMU_NUM_CHANNELS
from nursery.data.tokenizer import (
    FREQ_BUCKET_UNKNOWN,
    PAD_ID,
    classify_utterance_frequency_bucket,
    encode_utterance,
    filter_caregiver_utterances,
    load_bpe_tokenizer,
)

try:
    import torch

    _TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    _TORCH_AVAILABLE = False

ControlArm = Literal["real_imu", "video_only", "optical_flow", "placebo_noise", "time_shift"]
VALID_CONTROL_ARMS: tuple[ControlArm, ...] = (
    "real_imu",
    "video_only",
    "optical_flow",
    "placebo_noise",
    "time_shift",
)
AudioArm = Literal["none", "real_audio", "time_shift", "placebo_noise"]
VALID_AUDIO_ARMS: tuple[AudioArm, ...] = (
    "none",
    "real_audio",
    "time_shift",
    "placebo_noise",
)
TIER_ORDER: tuple[str, ...] = ("10%", "25%", "50%", "100%")


def _dir_has_npy(path: Path | None) -> bool:
    return path is not None and path.is_dir() and any(
        not p.name.startswith(".") for p in path.glob("*.npy")
    )


def configure_worker_threads() -> None:
    """Pin BLAS/OpenMP/Rayon/Tokenizers/OpenCV/PyTorch threads to 1 for HPC safety."""
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ):
        os.environ[var] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    with contextlib.suppress(ImportError, RuntimeError):
        import cv2  # type: ignore

        cv2.setNumThreads(1)
    with contextlib.suppress(ImportError, RuntimeError):
        import torch

        torch.set_num_threads(1)


def allowed_prefix_tiers(max_tier: str | None) -> set[str] | None:
    """Return cumulative nested prefix tiers up to ``max_tier`` (e.g. '25%' -> {'10%', '25%'})."""
    if max_tier is None or max_tier == "all":
        return None
    if max_tier not in TIER_ORDER:
        raise ValueError(f"Unknown prefix_tier {max_tier!r}; expected one of {TIER_ORDER} or 'all'")
    idx = TIER_ORDER.index(max_tier)
    return set(TIER_ORDER[: idx + 1])


def prefix_tier_slug(prefix_tier: str | None) -> str:
    """Return canonical filesystem-safe slug for a prefix tier (e.g. '10%' -> '10pct', 'all' -> 'all')."""
    allowed_prefix_tiers(prefix_tier)
    if prefix_tier is None or prefix_tier == "all":
        return "all"
    return prefix_tier.replace("%", "pct")


def resolve_tier_cache_paths(staging_root: Path, prefix_tier: str | None) -> dict[str, Path]:
    """Return canonical tier-scoped train-only cache artifact paths under ``caches/tiers/<slug>/``."""
    slug = prefix_tier_slug(prefix_tier)
    tier_dir = Path(staging_root) / "caches" / "tiers" / slug
    return {
        "tier_dir": tier_dir,
        "imu_stats_json": tier_dir / "imu_stats.json",
        "flow_stats_json": tier_dir / "flow_stats.json",
        "audio_stats_json": tier_dir / "audio_stats.json",
        "tokenizer_json": tier_dir / "bpe_tokenizer.json",
        "freq_buckets_json": tier_dir / "word_freq_buckets.json",
    }


def compute_non_wrapping_shift_start(
    *,
    clip_start_sec: float,
    clip_duration_sec: float,
    video_duration_sec: float,
    min_shift_sec: float,
    rng: np.random.Generator,
) -> float | None:
    """Sample a strictly non-wrapping shifted start time within the same video.

    Returns ``None`` when the video is too short (e.g. ``< 120 s``) to guarantee
    a shift of at least ``min_shift_sec`` without circular wraparound, signaling
    the caller to use the yoked cross-video fallback.
    """
    max_start = video_duration_sec - clip_duration_sec
    if max_start <= 0.0 or video_duration_sec < max(120.0, 2.0 * min_shift_sec + clip_duration_sec):
        return None

    left_hi = clip_start_sec - min_shift_sec
    right_lo = clip_start_sec + min_shift_sec
    intervals: list[tuple[float, float]] = []
    if left_hi >= 0.0:
        intervals.append((0.0, min(left_hi, max_start)))
    if right_lo <= max_start:
        intervals.append((max(0.0, right_lo), max_start))

    lengths = [max(0.0, hi - lo) for lo, hi in intervals]
    total_len = sum(lengths)
    if total_len <= 1e-6:
        # Pick the farthest boundary inside the video if still >= min_shift_sec away.
        candidates = [0.0, max_start]
        best = max(candidates, key=lambda c: abs(c - clip_start_sec))
        return best if abs(best - clip_start_sec) >= min_shift_sec else None

    pick = float(rng.uniform(0.0, total_len))
    for (lo, hi), length in zip(intervals, lengths):
        if pick <= length:
            return lo + pick
        pick -= length
    return intervals[-1][1]


def slice_and_resample_series(
    arr: np.ndarray,
    *,
    src_hz: float,
    start_sec: float,
    duration_sec: float,
    target_len: int,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Slice ``[start_sec, start_sec + duration_sec]``, resample to ``(C, target_len)``, standardize."""
    c_dim = arr.shape[1]
    if arr.shape[0] == 0 or target_len <= 0:
        return np.zeros((c_dim, max(0, target_len)), dtype=np.float32)

    t_query = start_sec + np.linspace(0.0, duration_sec, target_len, endpoint=False, dtype=np.float64)
    idx_f = np.clip(t_query * src_hz, 0.0, max(0.0, float(arr.shape[0] - 1)))
    lo = np.floor(idx_f).astype(np.int64)
    hi = np.minimum(lo + 1, arr.shape[0] - 1)
    alpha = (idx_f - lo)[:, None].astype(np.float32)

    vals_lo = np.asarray(arr[lo], dtype=np.float32)
    vals_hi = np.asarray(arr[hi], dtype=np.float32)
    interp = (1.0 - alpha) * vals_lo + alpha * vals_hi
    standardized = (interp - mean[None, :]) / np.maximum(std[None, :], 1e-4)
    standardized = np.clip(standardized, -10.0, 10.0)
    standardized = np.nan_to_num(standardized, nan=0.0, posinf=0.0, neginf=0.0)
    return standardized.T.astype(np.float32)  # (C, target_len)


def decode_video_timestamps(
    video_path: Path,
    timestamps_sec: np.ndarray,
    *,
    height: int = 256,
    width: int = 144,
) -> np.ndarray:
    """Decode exact portrait RGB frames ``(N, 3, H, W)`` in ``[-1, 1]`` via PyAV.

    Seeks near the minimum requested timestamp with ``thread_count = 1`` so a
    60-second stretch decodes only its needed frames with bounded worker threads.
    """
    import av  # type: ignore
    import cv2  # type: ignore

    cv2.setNumThreads(1)
    ts = np.asarray(timestamps_sec, dtype=np.float64)
    n_req = ts.size
    out = np.zeros((n_req, 3, height, width), dtype=np.float32)
    if n_req == 0:
        return out

    order = np.argsort(ts, kind="mergesort")
    sorted_ts = ts[order]
    min_t = float(sorted_ts[0])
    max_t = float(sorted_ts[-1])

    def _run_decode(allow_seek: bool) -> bool:
        with av.open(str(video_path)) as container:
            vstreams = [s for s in container.streams if s.type == "video"]
            if not vstreams:
                return True
            stream = vstreams[0]
            stream.thread_count = 1
            tb = float(stream.time_base) if stream.time_base is not None else 1.0
            start_pts = stream.start_time if stream.start_time is not None else 0
            avg_fps = float(stream.average_rate) if stream.average_rate else 15.0

            did_seek = False
            # Seek conservatively 2 seconds before min_t to land cleanly on a preceding keyframe.
            if allow_seek and min_t > 2.0 and stream.time_base is not None:
                seek_pts = start_pts + int(max(0.0, min_t - 2.0) / tb)
                try:
                    container.seek(seek_pts, stream=stream, backward=True, any_frame=False)
                    did_seek = True
                except (av.AVError, OSError):
                    return False

            cursor = 0
            last_img: np.ndarray | None = None
            frame_idx = 0

            for frame in container.decode(stream):
                if frame.pts is not None:
                    t_sec = (frame.pts - start_pts) * tb
                else:
                    t_sec = frame_idx / avg_fps
                frame_idx += 1

                if t_sec < sorted_ts[cursor] - (1.0 / max(avg_fps, 1.0)):
                    continue

                rgb = frame.to_ndarray(format="rgb24")
                resized = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
                # Scale [0, 255] -> [-1, 1] (zero web-dataset ImageNet mean/std).
                chw = (resized.astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)
                last_img = chw

                while cursor < n_req and t_sec >= sorted_ts[cursor] - 0.5 / max(avg_fps, 1.0):
                    out[order[cursor]] = chw
                    cursor += 1
                if cursor >= n_req or t_sec > max_t + 1.0:
                    break

            if last_img is not None:
                while cursor < n_req:
                    out[order[cursor]] = last_img
                    cursor += 1

            return not (did_seek and cursor == 0 and last_img is None)

    if not _run_decode(allow_seek=True):
        out.fill(0.0)
        _run_decode(allow_seek=False)

    return out


@dataclass(frozen=True)
class StretchDatasetConfig:
    """Configuration for contiguous 60-second stretch sampling."""

    control_arm: ControlArm = "real_imu"
    audio_arm: AudioArm = "none"
    stretch_sec: float = 60.0
    clips_per_stretch: int = 8
    frames_per_clip: int = 6
    clip_fps: float = 2.0
    height: int = 256
    width: int = 144
    imu_hz: float = DEFAULT_IMU_HZ
    flow_hz: float = DEFAULT_FLOW_HZ
    audio_hz: float = DEFAULT_AUDIO_HZ
    max_utterances: int = 16
    max_utt_tokens: int = 32
    min_transcript_conf: float = 0.5
    time_shift_min_sec: float = 30.0
    enforce_common_caches: bool = True
    seed: int = 0

    @property
    def clip_duration_sec(self) -> float:
        return max(1.0 / self.clip_fps, (self.frames_per_clip - 1) / self.clip_fps)

    @property
    def action_samples_per_clip(self) -> int:
        return max(8, round(self.clip_duration_sec * self.imu_hz))

    @property
    def audio_samples_per_clip(self) -> int:
        return max(8, round(self.clip_duration_sec * self.audio_hz))


def _deterministic_seed(*parts: Any) -> int:
    raw = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "little")


class BabyViewStretchDataset:
    """PyTorch-compatible Dataset yielding contiguous 60 s embodied stretches.

    Each ``__getitem__`` returns a dict of numpy arrays (auto-collated to
    tensors by ``torch.utils.data.DataLoader``):
    - ``frames``: ``(M, K, 3, H, W)`` float32 in ``[-1, 1]``
    - ``action``: ``(M, 9, L_a)`` float32 (standardized IMU / flow / noise / zeros / shifted)
    - ``clip_start_sec``: ``(M,)`` float32 (relative to stretch start)
    - ``clip_end_sec``: ``(M,)`` float32 (relative to stretch start)
    - ``utt_tokens``: ``(U_max, L_tok)`` int64
    - ``utt_lengths``: ``(U_max,)`` int64
    - ``utt_onset_sec``: ``(U_max,)`` float32 (relative to stretch start)
    - ``utt_valid``: ``(U_max,)`` bool
    - ``utt_freq_bucket``: ``(U_max,)`` int64
    """

    def __init__(
        self,
        *,
        manifest_path: Path,
        video_dir: Path,
        imu_cache_dir: Path | None = None,
        flow_cache_dir: Path | None = None,
        audio_cache_dir: Path | None = None,
        transcript_csv: Path | None = None,
        tokenizer_json: Path | None = None,
        imu_stats_json: Path | None = None,
        flow_stats_json: Path | None = None,
        audio_stats_json: Path | None = None,
        freq_buckets_json: Path | None = None,
        split: str = "train",
        prefix_tier: str | None = "10%",
        config: StretchDatasetConfig | None = None,
        video_decoder: Callable[[Path, np.ndarray, int, int], np.ndarray] | None = None,
        allowed_recording_ids: Collection[str] | None = None,
    ) -> None:
        self.config = config or StretchDatasetConfig()
        if self.config.control_arm not in VALID_CONTROL_ARMS:
            raise ValueError(f"Unsupported control_arm: {self.config.control_arm}")
        if self.config.audio_arm not in VALID_AUDIO_ARMS:
            raise ValueError(f"Unsupported audio_arm: {self.config.audio_arm}")
        self.split = split
        self.prefix_tier = prefix_tier
        self.video_dir = Path(video_dir)
        self.imu_cache_dir = Path(imu_cache_dir) if imu_cache_dir else None
        self.flow_cache_dir = Path(flow_cache_dir) if flow_cache_dir else None
        self.audio_cache_dir = Path(audio_cache_dir) if audio_cache_dir else None
        self._video_decoder = video_decoder

        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        tiers = allowed_prefix_tiers(prefix_tier)
        allowed_rec_set = frozenset(allowed_recording_ids) if allowed_recording_ids is not None else None

        # Enforce uniform .mp4 + IMU + flow (+ audio when active) eligibility across all arms
        # so every control arm trains on the exact same recording and stretch set.
        require_imu = (self.config.control_arm in ("real_imu", "time_shift")) or (
            self.config.enforce_common_caches and _dir_has_npy(self.imu_cache_dir)
        )
        require_flow = (self.config.control_arm == "optical_flow") or (
            self.config.enforce_common_caches and _dir_has_npy(self.flow_cache_dir)
        )
        require_audio = (self.config.audio_arm in ("real_audio", "time_shift")) or (
            self.config.enforce_common_caches
            and self.config.audio_arm != "none"
            and _dir_has_npy(self.audio_cache_dir)
        )

        self.recordings: list[dict[str, Any]] = []
        for rec in manifest.get("recordings", []):
            if split and rec.get("split") != split:
                continue
            if tiers is not None and rec.get("prefix_tier") not in tiers:
                continue
            uvid = str(rec["unique_video_id"])
            if allowed_rec_set is not None and uvid not in allowed_rec_set:
                continue
            vid_path = self.video_dir / f"{uvid}.mp4"
            if not vid_path.is_file():
                continue
            dur = float(rec.get("duration_sec") or 0.0)
            if dur < self.config.stretch_sec:
                continue
            imu_path = self.imu_cache_dir / f"{uvid}.npy" if self.imu_cache_dir else None
            flow_path = self.flow_cache_dir / f"{uvid}.npy" if self.flow_cache_dir else None
            audio_path = self.audio_cache_dir / f"{uvid}.npy" if self.audio_cache_dir else None
            if require_imu and (imu_path is None or not imu_path.is_file()):
                continue
            if require_flow and (flow_path is None or not flow_path.is_file()):
                continue
            if require_audio and (audio_path is None or not audio_path.is_file()):
                continue
            self.recordings.append(
                {
                    "unique_video_id": uvid,
                    "video_path": vid_path,
                    "imu_path": imu_path,
                    "flow_path": flow_path,
                    "audio_path": audio_path,
                    "duration_sec": dur,
                }
            )

        self.imu_mean, self.imu_std = self._load_stats(imu_stats_json, IMU_NUM_CHANNELS)
        self.flow_mean, self.flow_std = self._load_stats(flow_stats_json, FLOW_NUM_CHANNELS)
        self.audio_mean, self.audio_std = self._load_stats(audio_stats_json, AUDIO_NUM_CHANNELS)

        self.tokenizer = load_bpe_tokenizer(tokenizer_json) if tokenizer_json and tokenizer_json.is_file() else None
        self.frequent_words: frozenset[str] = frozenset()
        self.medium_words: frozenset[str] = frozenset()
        if freq_buckets_json and freq_buckets_json.is_file():
            fb = json.loads(freq_buckets_json.read_text(encoding="utf-8"))
            self.frequent_words = frozenset(fb.get("frequent_words", []))
            self.medium_words = frozenset(fb.get("medium_words", []))

        self.transcripts: dict[str, list[dict[str, Any]]] = {}
        if transcript_csv and transcript_csv.is_file() and self.recordings:
            allowed_ids = {r["unique_video_id"] for r in self.recordings}
            raw_tr = load_transcripts_by_video(transcript_csv, allowed_video_ids=allowed_ids)
            for uvid, utts in raw_tr.items():
                self.transcripts[uvid] = filter_caregiver_utterances(
                    utts, min_confidence=self.config.min_transcript_conf
                )

        # Build non-overlapping stretch index across recordings (1 stretch per 60 s).
        self.stretches: list[tuple[int, float]] = []
        for rec_idx, rec in enumerate(self.recordings):
            n_stretches = max(1, math.floor(rec["duration_sec"] / self.config.stretch_sec))
            for s_idx in range(n_stretches):
                start_sec = min(
                    s_idx * self.config.stretch_sec,
                    max(0.0, rec["duration_sec"] - self.config.stretch_sec),
                )
                self.stretches.append((rec_idx, float(start_sec)))

        self._epoch = 0
        self._epoch_shared = (
            torch.zeros((), dtype=torch.int64).share_memory_() if _TORCH_AVAILABLE else None
        )

    @staticmethod
    def _load_stats(path: Path | None, n_channels: int) -> tuple[np.ndarray, np.ndarray]:
        if path is not None and path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            mean = np.asarray(data["mean"], dtype=np.float32)
            std = np.asarray(data["std"], dtype=np.float32)
            if mean.shape == (n_channels,) and std.shape == (n_channels,):
                return mean, std
        return np.zeros(n_channels, dtype=np.float32), np.ones(n_channels, dtype=np.float32)

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)
        if self._epoch_shared is not None:
            self._epoch_shared.fill_(int(epoch))

    def _current_epoch(self) -> int:
        if self._epoch_shared is not None:
            return int(self._epoch_shared.item())
        return self._epoch

    def __len__(self) -> int:
        return len(self.stretches)

    def _decode_frames(self, video_path: Path, timestamps_sec: np.ndarray) -> np.ndarray:
        cfg = self.config
        if self._video_decoder is not None:
            return self._video_decoder(video_path, timestamps_sec, cfg.height, cfg.width)
        return decode_video_timestamps(video_path, timestamps_sec, height=cfg.height, width=cfg.width)

    def _load_action_for_clips(
        self,
        rec_idx: int,
        clip_starts_abs: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        cfg = self.config
        m_clips = cfg.clips_per_stretch
        l_a = cfg.action_samples_per_clip
        clip_dur = cfg.clip_duration_sec
        rec = self.recordings[rec_idx]

        if cfg.control_arm == "video_only":
            return np.zeros((m_clips, IMU_NUM_CHANNELS, l_a), dtype=np.float32)

        if cfg.control_arm == "placebo_noise":
            return rng.standard_normal((m_clips, IMU_NUM_CHANNELS, l_a)).astype(np.float32)

        if cfg.control_arm == "optical_flow":
            flow_arr = np.load(rec["flow_path"], mmap_mode="r")
            return np.stack(
                [
                    slice_and_resample_series(
                        flow_arr,
                        src_hz=cfg.flow_hz,
                        start_sec=float(t0),
                        duration_sec=clip_dur,
                        target_len=l_a,
                        mean=self.flow_mean,
                        std=self.flow_std,
                    )
                    for t0 in clip_starts_abs
                ],
                axis=0,
            )

        imu_arr = np.load(rec["imu_path"], mmap_mode="r")
        if cfg.control_arm == "real_imu":
            return np.stack(
                [
                    slice_and_resample_series(
                        imu_arr,
                        src_hz=cfg.imu_hz,
                        start_sec=float(t0),
                        duration_sec=clip_dur,
                        target_len=l_a,
                        mean=self.imu_mean,
                        std=self.imu_std,
                    )
                    for t0 in clip_starts_abs
                ],
                axis=0,
            )

        # control_arm == "time_shift": non-wrapping linear shift with yoked cross-video fallback.
        out = np.zeros((m_clips, IMU_NUM_CHANNELS, l_a), dtype=np.float32)
        dur = rec["duration_sec"]
        yoke_arr: np.ndarray | None = None
        yoke_dur: float = 0.0
        for i, t0 in enumerate(clip_starts_abs):
            shifted_t0 = compute_non_wrapping_shift_start(
                clip_start_sec=float(t0),
                clip_duration_sec=clip_dur,
                video_duration_sec=dur,
                min_shift_sec=cfg.time_shift_min_sec,
                rng=rng,
            )
            if shifted_t0 is not None:
                out[i] = slice_and_resample_series(
                    imu_arr,
                    src_hz=cfg.imu_hz,
                    start_sec=shifted_t0,
                    duration_sec=clip_dur,
                    target_len=l_a,
                    mean=self.imu_mean,
                    std=self.imu_std,
                )
            else:
                # Short video (<120 s): yoked cross-video fallback preserves real IMU marginals.
                if yoke_arr is None:
                    if len(self.recordings) > 1:
                        other_idx = int(rng.integers(0, len(self.recordings) - 1))
                        if other_idx >= rec_idx:
                            other_idx += 1
                        yoke_rec = self.recordings[other_idx]
                        yoke_arr = np.load(yoke_rec["imu_path"], mmap_mode="r")
                        yoke_dur = yoke_rec["duration_sec"]
                    else:
                        # Single-video edge case: shift as far away as possible without wrapping.
                        yoke_arr = imu_arr
                        yoke_dur = dur
                yoke_max = max(0.0, yoke_dur - clip_dur)
                yoke_t0 = float(rng.uniform(0.0, yoke_max)) if yoke_max > 0 else 0.0
                out[i] = slice_and_resample_series(
                    yoke_arr,
                    src_hz=cfg.imu_hz,
                    start_sec=yoke_t0,
                    duration_sec=clip_dur,
                    target_len=l_a,
                    mean=self.imu_mean,
                    std=self.imu_std,
                )
        return out

    def _load_utterances(
        self,
        uvid: str,
        stretch_start: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cfg = self.config
        u_max = cfg.max_utterances
        l_tok = cfg.max_utt_tokens

        tokens = np.full((u_max, l_tok), PAD_ID, dtype=np.int64)
        lengths = np.zeros(u_max, dtype=np.int64)
        onsets = np.zeros(u_max, dtype=np.float32)
        valid = np.zeros(u_max, dtype=bool)
        buckets = np.full(u_max, FREQ_BUCKET_UNKNOWN, dtype=np.int64)

        stretch_end = stretch_start + cfg.stretch_sec
        utts = [
            u
            for u in self.transcripts.get(uvid, [])
            if stretch_start <= u["onset_sec"] <= stretch_end
        ]
        if not utts:
            return tokens, lengths, onsets, valid, buckets

        # If more than U_max utterances occur in a 60 s window, subsample evenly in time.
        if len(utts) > u_max:
            picks = np.linspace(0, len(utts) - 1, u_max, dtype=np.int64)
            utts = [utts[int(p)] for p in picks]

        for idx, utt in enumerate(utts):
            text = utt["text"]
            if self.tokenizer is not None:
                ids, vlen = encode_utterance(self.tokenizer, text, max_tokens=l_tok)
                tokens[idx] = ids
                lengths[idx] = vlen
            onsets[idx] = float(utt["onset_sec"] - stretch_start)
            valid[idx] = True
            buckets[idx] = classify_utterance_frequency_bucket(
                text, self.frequent_words, self.medium_words
            )

        return tokens, lengths, onsets, valid, buckets

    def _load_audio_for_clips(
        self,
        rec_idx: int,
        clip_starts_abs: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        cfg = self.config
        m_clips = cfg.clips_per_stretch
        l_aud = cfg.audio_samples_per_clip
        clip_dur = cfg.clip_duration_sec
        rec = self.recordings[rec_idx]

        if cfg.audio_arm == "placebo_noise":
            return rng.standard_normal((m_clips, AUDIO_NUM_CHANNELS, l_aud)).astype(np.float32)

        aud_arr = np.load(rec["audio_path"], mmap_mode="r")
        if cfg.audio_arm == "real_audio":
            return np.stack(
                [
                    slice_and_resample_series(
                        aud_arr,
                        src_hz=cfg.audio_hz,
                        start_sec=float(t0),
                        duration_sec=clip_dur,
                        target_len=l_aud,
                        mean=self.audio_mean,
                        std=self.audio_std,
                    )
                    for t0 in clip_starts_abs
                ],
                axis=0,
            )

        # audio_arm == "time_shift": non-wrapping linear shift with yoked cross-video fallback.
        out = np.zeros((m_clips, AUDIO_NUM_CHANNELS, l_aud), dtype=np.float32)
        dur = rec["duration_sec"]
        yoke_arr: np.ndarray | None = None
        yoke_dur: float = 0.0
        for i, t0 in enumerate(clip_starts_abs):
            shifted_t0 = compute_non_wrapping_shift_start(
                clip_start_sec=float(t0),
                clip_duration_sec=clip_dur,
                video_duration_sec=dur,
                min_shift_sec=cfg.time_shift_min_sec,
                rng=rng,
            )
            if shifted_t0 is not None:
                out[i] = slice_and_resample_series(
                    aud_arr,
                    src_hz=cfg.audio_hz,
                    start_sec=shifted_t0,
                    duration_sec=clip_dur,
                    target_len=l_aud,
                    mean=self.audio_mean,
                    std=self.audio_std,
                )
            else:
                if yoke_arr is None:
                    if len(self.recordings) > 1:
                        other_idx = int(rng.integers(0, len(self.recordings) - 1))
                        if other_idx >= rec_idx:
                            other_idx += 1
                        yoke_rec = self.recordings[other_idx]
                        yoke_arr = np.load(yoke_rec["audio_path"], mmap_mode="r")
                        yoke_dur = yoke_rec["duration_sec"]
                    else:
                        yoke_arr = aud_arr
                        yoke_dur = dur
                yoke_max = max(0.0, yoke_dur - clip_dur)
                yoke_t0 = float(rng.uniform(0.0, yoke_max)) if yoke_max > 0 else 0.0
                out[i] = slice_and_resample_series(
                    yoke_arr,
                    src_hz=cfg.audio_hz,
                    start_sec=yoke_t0,
                    duration_sec=clip_dur,
                    target_len=l_aud,
                    mean=self.audio_mean,
                    std=self.audio_std,
                )
        return out

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        cfg = self.config
        rec_idx, base_start = self.stretches[index]
        rec = self.recordings[rec_idx]
        cur_epoch = self._current_epoch()
        # Separate window-jitter RNG from control_arm/audio_arm RNGs so all arms
        # sample bit-identical video frame timestamps and caregiver utterances per batch.
        window_rng = np.random.default_rng(_deterministic_seed(cfg.seed, cur_epoch, index, "window"))
        action_rng = np.random.default_rng(_deterministic_seed(cfg.seed, cur_epoch, index, cfg.control_arm))

        # Apply small random start jitter during training while staying inside [0, dur - stretch_sec].
        max_stretch_start = max(0.0, rec["duration_sec"] - cfg.stretch_sec)
        if self.split == "train" and max_stretch_start > 0.0:
            jitter = float(window_rng.uniform(-0.25 * cfg.stretch_sec, 0.25 * cfg.stretch_sec))
            stretch_start = float(np.clip(base_start + jitter, 0.0, max_stretch_start))
        else:
            stretch_start = base_start

        m_clips = cfg.clips_per_stretch
        k_frames = cfg.frames_per_clip
        clip_dur = cfg.clip_duration_sec

        # Place M ordered clips evenly across the 60 s stretch.
        usable_span = max(0.0, cfg.stretch_sec - clip_dur)
        if m_clips == 1:
            rel_starts = np.array([0.0], dtype=np.float64)
        else:
            rel_starts = np.linspace(0.0, usable_span, m_clips, dtype=np.float64)
        clip_starts_abs = stretch_start + rel_starts
        clip_ends_rel = rel_starts + clip_dur

        frame_offsets = np.arange(k_frames, dtype=np.float64) / cfg.clip_fps
        all_frame_ts = (clip_starts_abs[:, None] + frame_offsets[None, :]).reshape(-1)
        all_frame_ts = np.clip(all_frame_ts, 0.0, max(0.0, rec["duration_sec"] - 1e-3))

        frames_flat = self._decode_frames(rec["video_path"], all_frame_ts)
        frames = frames_flat.reshape(m_clips, k_frames, 3, cfg.height, cfg.width)
        action = self._load_action_for_clips(rec_idx, clip_starts_abs, action_rng)
        utt_tokens, utt_lengths, utt_onsets, utt_valid, utt_buckets = self._load_utterances(
            rec["unique_video_id"], stretch_start
        )

        sample: dict[str, np.ndarray] = {
            "frames": frames,
            "action": action,
            "clip_start_sec": rel_starts.astype(np.float32),
            "clip_end_sec": clip_ends_rel.astype(np.float32),
            "utt_tokens": utt_tokens,
            "utt_lengths": utt_lengths,
            "utt_onset_sec": utt_onsets,
            "utt_valid": utt_valid,
            "utt_freq_bucket": utt_buckets,
        }
        if cfg.audio_arm != "none":
            audio_rng = np.random.default_rng(
                _deterministic_seed(cfg.seed, cur_epoch, index, "audio", cfg.audio_arm)
            )
            sample["audio"] = self._load_audio_for_clips(rec_idx, clip_starts_abs, audio_rng)
        return sample
