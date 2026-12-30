"""Offline 16 kHz 64-channel log-mel raw audio cache extraction from BabyView MP4s.

Extracts a uniform ``50 Hz`` (``20 ms`` hop, ``32 ms`` Hann STFT ``n_fft = 512``)
64-bin Slaney-normalized log-mel spectrogram spanning ``[50 Hz, 8000 Hz]`` directly
from the ``16 kHz`` mono audio track of BabyView MP4 recordings via PyAV — zero
video re-downloads and zero external audio-library dependencies required.

Captures both infant-directed speech prosody ($F_0$ pitch harmonics, pause
boundaries) and non-lexical physical object impact transients for Game ④
bidirectional ``Video <-> Audio`` latent cross-prediction, while gracefully
producing a deterministic silent log-floor cache when a recording lacks an audio
track so recording eligibility remains 100% uniform across all control arms.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import Any

import numpy as np

AUDIO_SAMPLE_RATE = 16000
AUDIO_N_FFT = 512
AUDIO_HOP_LENGTH = 320  # 320 / 16000 = 20 ms -> exact 50.0 Hz uniform grid
DEFAULT_AUDIO_HZ = float(AUDIO_SAMPLE_RATE) / float(AUDIO_HOP_LENGTH)
AUDIO_NUM_CHANNELS = 64
AUDIO_FMIN_HZ = 50.0
AUDIO_FMAX_HZ = 8000.0
AUDIO_LOG_FLOOR_DB = -80.0
AUDIO_CHANNELS: tuple[str, ...] = tuple(f"log_mel_{i:02d}" for i in range(AUDIO_NUM_CHANNELS))


def _hz_to_mel_htk(freq_hz: np.ndarray | float) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(freq_hz, dtype=np.float64) / 700.0)


def _mel_to_hz_htk(mel: np.ndarray | float) -> np.ndarray:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


@functools.lru_cache(maxsize=8)
def build_mel_filterbank(
    *,
    sample_rate: int = AUDIO_SAMPLE_RATE,
    n_fft: int = AUDIO_N_FFT,
    n_mels: int = AUDIO_NUM_CHANNELS,
    fmin: float = AUDIO_FMIN_HZ,
    fmax: float = AUDIO_FMAX_HZ,
) -> np.ndarray:
    """Construct an area-normalized triangular mel filterbank ``(n_mels, n_fft // 2 + 1)``."""
    if n_mels <= 0 or n_fft <= 0 or sample_rate <= 0:
        raise ValueError("sample_rate, n_fft, and n_mels must be positive")
    nyquist = 0.5 * float(sample_rate)
    hi_hz = min(float(fmax), nyquist)
    lo_hz = max(0.0, min(float(fmin), hi_hz - 1.0))

    fft_freqs = np.linspace(0.0, nyquist, n_fft // 2 + 1, dtype=np.float64)
    mel_points = np.linspace(_hz_to_mel_htk(lo_hz), _hz_to_mel_htk(hi_hz), n_mels + 2)
    hz_points = _mel_to_hz_htk(mel_points)

    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for m in range(n_mels):
        f_left, f_center, f_right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        up_denom = max(f_center - f_left, 1e-8)
        dn_denom = max(f_right - f_center, 1e-8)
        up_slope = (fft_freqs - f_left) / up_denom
        dn_slope = (f_right - fft_freqs) / dn_denom
        tri = np.maximum(0.0, np.minimum(up_slope, dn_slope))
        # Slaney area normalization keeps energy scale balanced across low and high bands.
        enorm = 2.0 / max(f_right - f_left, 1e-8)
        fb[m] = tri * enorm
    return fb.astype(np.float32)


def waveform_to_log_mel(
    waveform: np.ndarray,
    *,
    sample_rate: int = AUDIO_SAMPLE_RATE,
    n_fft: int = AUDIO_N_FFT,
    hop_length: int = AUDIO_HOP_LENGTH,
    n_mels: int = AUDIO_NUM_CHANNELS,
    duration_sec: float | None = None,
    hz: float = DEFAULT_AUDIO_HZ,
) -> np.ndarray:
    """Convert a 1D ``16 kHz`` mono waveform into a uniform ``(T, n_mels)`` dB log-mel grid."""
    wav = np.asarray(waveform, dtype=np.float32).reshape(-1)
    inferred_dur = float(wav.size) / float(max(sample_rate, 1))
    dur = float(duration_sec) if (duration_sec is not None and duration_sec > 0.0) else inferred_dur
    if dur <= 0.0:
        raise ValueError("Audio duration_sec must be positive")

    target_frames = max(1, round(dur * hz))
    if wav.size == 0:
        return np.full((target_frames, n_mels), AUDIO_LOG_FLOOR_DB, dtype=np.float32)

    fb = build_mel_filterbank(sample_rate=sample_rate, n_fft=n_fft, n_mels=n_mels)  # (M, F)
    window = np.hanning(n_fft).astype(np.float32)

    pad = n_fft // 2
    padded = np.pad(wav, (pad, pad), mode="constant")
    if padded.size < n_fft:
        padded = np.pad(padded, (0, n_fft - padded.size), mode="constant")

    n_stft_frames = 1 + (padded.size - n_fft) // hop_length
    mel_chunks: list[np.ndarray] = []
    # Process in 2,048-frame (~41 s) chunks so peak memory stays < 10 MB per worker.
    chunk_frames = 2048
    for start_f in range(0, n_stft_frames, chunk_frames):
        end_f = min(n_stft_frames, start_f + chunk_frames)
        count_f = end_f - start_f
        sample_lo = start_f * hop_length
        sample_hi = sample_lo + (count_f - 1) * hop_length + n_fft
        seg = padded[sample_lo:sample_hi]
        frames = np.lib.stride_tricks.sliding_window_view(seg, n_fft)[::hop_length][:count_f]
        spec = np.fft.rfft(frames * window[None, :], n=n_fft, axis=-1)
        power = (spec.real.astype(np.float32) ** 2 + spec.imag.astype(np.float32) ** 2) / float(n_fft)
        mel_power = power @ fb.T  # (count_f, n_mels)
        log_mel = 10.0 * np.log10(np.maximum(mel_power, 10.0 ** (AUDIO_LOG_FLOOR_DB / 10.0)))
        mel_chunks.append(np.clip(log_mel, AUDIO_LOG_FLOOR_DB, 40.0).astype(np.float32))

    raw_mel = np.vstack(mel_chunks) if mel_chunks else np.full((1, n_mels), AUDIO_LOG_FLOOR_DB, dtype=np.float32)
    stft_hz = float(sample_rate) / float(hop_length)
    if abs(stft_hz - hz) < 1e-6:
        if raw_mel.shape[0] >= target_frames:
            out = raw_mel[:target_frames]
        else:
            pad_rows = np.full((target_frames - raw_mel.shape[0], n_mels), AUDIO_LOG_FLOOR_DB, dtype=np.float32)
            out = np.vstack([raw_mel, pad_rows])
    else:
        src_t = np.arange(raw_mel.shape[0], dtype=np.float64) / stft_hz
        dst_t = np.arange(target_frames, dtype=np.float64) / hz
        out = np.empty((target_frames, n_mels), dtype=np.float32)
        for ch in range(n_mels):
            out[:, ch] = np.interp(dst_t, src_t, raw_mel[:, ch]).astype(np.float32)

    return np.nan_to_num(out, nan=AUDIO_LOG_FLOOR_DB, posinf=40.0, neginf=AUDIO_LOG_FLOOR_DB)


def decode_mono_16khz_waveform(
    video_path: Path,
    *,
    duration_sec: float | None = None,
    sample_rate: int = AUDIO_SAMPLE_RATE,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Decode ``16 kHz`` mono float32 PCM from an MP4 container onto a PTS-aligned timeline."""
    import av  # type: ignore

    chunks: list[tuple[float, np.ndarray]] = []
    has_audio = False
    max_t = 0.0

    with av.open(str(video_path)) as container:
        container_dur = (
            float(container.duration) / 1_000_000.0
            if getattr(container, "duration", None)
            else 0.0
        )
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if audio_streams:
            has_audio = True
            stream = audio_streams[0]
            stream.thread_count = 1
            start_sec = (
                float(stream.start_time * stream.time_base)
                if (stream.start_time is not None and stream.time_base is not None)
                else 0.0
            )
            resampler = av.AudioResampler(format="flt", layout="mono", rate=sample_rate)
            sample_cursor = 0

            def _collect(rframes: list[Any]) -> None:
                nonlocal sample_cursor, max_t
                for rframe in rframes:
                    arr = rframe.to_ndarray().reshape(-1).astype(np.float32)
                    if arr.size == 0:
                        continue
                    if rframe.pts is not None and rframe.time_base is not None:
                        t0 = max(0.0, float(rframe.pts * rframe.time_base) - start_sec)
                    else:
                        t0 = float(sample_cursor) / float(sample_rate)
                    sample_cursor += arr.size
                    max_t = max(max_t, t0 + float(arr.size) / float(sample_rate))
                    chunks.append((t0, np.clip(arr, -1.0, 1.0)))

            for frame in container.decode(stream):
                _collect(resampler.resample(frame))
            _collect(resampler.resample(None))

    dur = (
        float(duration_sec)
        if (duration_sec is not None and duration_sec > 0.0)
        else (max_t if max_t > 0.0 else container_dur)
    )
    if dur <= 0.0:
        raise ValueError("Non-positive media duration while decoding 16 kHz audio")

    total_samples = max(1, round(dur * sample_rate))
    timeline = np.zeros(total_samples, dtype=np.float32)
    for t0, seg in chunks:
        lo = max(0, round(t0 * sample_rate))
        if lo >= total_samples:
            continue
        take = min(seg.size, total_samples - lo)
        if take > 0:
            timeline[lo : lo + take] = seg[:take]

    meta = {
        "sample_rate": sample_rate,
        "duration_sec": round(dur, 4),
        "has_audio_stream": has_audio,
        "num_pcm_samples": total_samples,
    }
    return timeline, meta


def extract_audio_mel_array(
    video_path: Path,
    *,
    duration_sec: float | None = None,
    hz: float = DEFAULT_AUDIO_HZ,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract a uniform ``hz`` 64-channel ``16 kHz`` log-mel spectrogram ``(T, 64)``."""
    waveform, pcm_meta = decode_mono_16khz_waveform(video_path, duration_sec=duration_sec)
    dur = float(pcm_meta["duration_sec"])
    arr = waveform_to_log_mel(
        waveform,
        sample_rate=AUDIO_SAMPLE_RATE,
        duration_sec=dur,
        hz=hz,
    )
    meta = {
        **pcm_meta,
        "hz": hz,
        "num_frames": int(arr.shape[0]),
        "num_channels": int(arr.shape[1]),
    }
    return arr, meta


def write_audio_cache_file(
    video_path: Path,
    out_npy_path: Path,
    *,
    duration_sec: float | None = None,
    hz: float = DEFAULT_AUDIO_HZ,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Extract and atomically write a ``0o600`` ``float16`` ``(T, 64)`` ``.npy`` audio cache."""
    if out_npy_path.exists() and not overwrite:
        arr = np.load(out_npy_path, mmap_mode="r")
        return {"reused": True, "shape": list(arr.shape), "hz": hz}

    arr, meta = extract_audio_mel_array(video_path, duration_sec=duration_sec, hz=hz)
    out_npy_path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(out_npy_path.parent, 0o700)
    tmp = out_npy_path.with_name(out_npy_path.name + ".partial")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as handle:
        np.save(handle, np.clip(arr, -65000.0, 65000.0).astype(np.float16))
    os.chmod(tmp, 0o600)
    os.replace(tmp, out_npy_path)
    meta["reused"] = False
    meta["shape"] = list(arr.shape)
    return meta


def compute_audio_channel_stats(
    npy_paths: list[Path],
    *,
    min_std: float = 1e-4,
) -> dict[str, Any]:
    """Compute train-split-only per-channel mean and std over ``16 kHz`` audio ``.npy`` caches."""
    total_count = 0
    used_files = 0
    sum_c = np.zeros(AUDIO_NUM_CHANNELS, dtype=np.float64)
    sq_sum_c = np.zeros(AUDIO_NUM_CHANNELS, dtype=np.float64)

    for path in npy_paths:
        if not path.exists():
            continue
        arr = np.asarray(np.load(path, mmap_mode="r"), dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != AUDIO_NUM_CHANNELS or arr.shape[0] == 0:
            continue
        finite = np.all(np.isfinite(arr), axis=1)
        arr = arr[finite]
        if arr.shape[0] == 0:
            continue
        used_files += 1
        total_count += arr.shape[0]
        sum_c += arr.sum(axis=0)
        sq_sum_c += (arr * arr).sum(axis=0)

    if total_count == 0:
        return {
            "channels": list(AUDIO_CHANNELS),
            "num_files": 0,
            "num_samples": 0,
            "mean": [0.0] * AUDIO_NUM_CHANNELS,
            "std": [1.0] * AUDIO_NUM_CHANNELS,
        }

    mean = sum_c / total_count
    var = np.maximum(sq_sum_c / total_count - mean * mean, min_std * min_std)
    std = np.sqrt(var)
    return {
        "channels": list(AUDIO_CHANNELS),
        "num_files": used_files,
        "num_samples": int(total_count),
        "mean": [round(float(x), 6) for x in mean],
        "std": [round(float(x), 6) for x in std],
    }
