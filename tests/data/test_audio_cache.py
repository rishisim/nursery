"""Unit tests for offline 16 kHz 64-channel log-mel raw audio cache extraction."""

from __future__ import annotations

import fractions
import os
import stat
from pathlib import Path

import numpy as np
import pytest

from nursery.data.audio_cache import (
    AUDIO_LOG_FLOOR_DB,
    AUDIO_NUM_CHANNELS,
    AUDIO_SAMPLE_RATE,
    DEFAULT_AUDIO_HZ,
    build_mel_filterbank,
    compute_audio_channel_stats,
    waveform_to_log_mel,
    write_audio_cache_file,
)


def _write_test_mp4(path: Path, *, with_audio: bool, freq_hz: float = 440.0, duration_sec: float = 1.5) -> None:
    av = pytest.importorskip("av")
    container = av.open(str(path), mode="w")
    try:
        vstream = container.add_stream("mpeg4", rate=15)
        vstream.width = 64
        vstream.height = 64
        vstream.pix_fmt = "yuv420p"
        astream = None
        if with_audio:
            astream = container.add_stream("aac", rate=AUDIO_SAMPLE_RATE)
            astream.layout = "mono"

        n_vframes = round(duration_sec * 15)
        for idx in range(n_vframes):
            frame = av.VideoFrame.from_ndarray(np.full((64, 64, 3), (idx * 17) % 255, dtype=np.uint8), format="rgb24")
            for pkt in vstream.encode(frame):
                container.mux(pkt)
        for pkt in vstream.encode():
            container.mux(pkt)

        if astream is not None:
            total_samples = round(duration_sec * AUDIO_SAMPLE_RATE)
            t = np.arange(total_samples, dtype=np.float32) / float(AUDIO_SAMPLE_RATE)
            sine = (0.5 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
            chunk = 1024
            for lo in range(0, total_samples, chunk):
                seg = sine[lo : lo + chunk][None, :]
                aframe = av.AudioFrame.from_ndarray(seg, format="fltp", layout="mono")
                aframe.sample_rate = AUDIO_SAMPLE_RATE
                aframe.pts = lo
                aframe.time_base = fractions.Fraction(1, AUDIO_SAMPLE_RATE)
                for pkt in astream.encode(aframe):
                    container.mux(pkt)
            for pkt in astream.encode():
                container.mux(pkt)
    finally:
        container.close()


def test_mel_filterbank_and_waveform_frequency_separation():
    fb = build_mel_filterbank()
    assert fb.shape == (AUDIO_NUM_CHANNELS, 257)
    assert np.all(fb >= 0.0)

    t = np.arange(AUDIO_SAMPLE_RATE * 2, dtype=np.float32) / float(AUDIO_SAMPLE_RATE)
    low_tone = 0.6 * np.sin(2.0 * np.pi * 220.0 * t)
    high_tone = 0.6 * np.sin(2.0 * np.pi * 4200.0 * t)

    mel_low = waveform_to_log_mel(low_tone, duration_sec=2.0)
    mel_high = waveform_to_log_mel(high_tone, duration_sec=2.0)
    assert mel_low.shape == (round(2.0 * DEFAULT_AUDIO_HZ), AUDIO_NUM_CHANNELS)
    assert mel_high.shape == mel_low.shape

    peak_bin_low = int(np.argmax(mel_low.mean(axis=0)))
    peak_bin_high = int(np.argmax(mel_high.mean(axis=0)))
    assert peak_bin_low < 16
    assert peak_bin_high > 45

    # Empty waveform edge case returns exact silent floor without NaNs.
    mel_empty = waveform_to_log_mel(np.empty(0, dtype=np.float32), duration_sec=1.0)
    assert mel_empty.shape == (50, AUDIO_NUM_CHANNELS)
    assert np.allclose(mel_empty, AUDIO_LOG_FLOOR_DB)

    with pytest.raises(ValueError):
        waveform_to_log_mel(np.empty(0, dtype=np.float32), duration_sec=0.0)


def test_write_audio_cache_mp4_with_and_without_audio_and_private_perms(tmp_path: Path):
    mp4_with = tmp_path / "with_audio.mp4"
    mp4_mute = tmp_path / "no_audio_track.mp4"
    _write_test_mp4(mp4_with, with_audio=True, freq_hz=600.0, duration_sec=1.5)
    _write_test_mp4(mp4_mute, with_audio=False, duration_sec=1.5)

    out_dir = tmp_path / "caches" / "audio_16khz"
    npy_with = out_dir / "with_audio.npy"
    npy_mute = out_dir / "no_audio_track.npy"

    prev_umask = os.umask(0o022)
    try:
        meta_with = write_audio_cache_file(mp4_with, npy_with, duration_sec=1.5)
        meta_reused = write_audio_cache_file(mp4_with, npy_with, duration_sec=1.5)
        meta_mute = write_audio_cache_file(mp4_mute, npy_mute, duration_sec=1.5)
    finally:
        os.umask(prev_umask)

    assert meta_with["reused"] is False and meta_with["has_audio_stream"] is True
    assert meta_reused["reused"] is True
    assert meta_mute["reused"] is False and meta_mute["has_audio_stream"] is False

    assert stat.S_IMODE(out_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(npy_with.stat().st_mode) == 0o600
    assert stat.S_IMODE(npy_mute.stat().st_mode) == 0o600

    arr_with = np.load(npy_with)
    arr_mute = np.load(npy_mute)
    assert arr_with.shape == (75, AUDIO_NUM_CHANNELS)
    assert arr_mute.shape == (75, AUDIO_NUM_CHANNELS)
    assert arr_with.dtype == np.float16
    assert float(arr_with.max()) > float(arr_mute.max()) + 20.0
    assert np.allclose(arr_mute.astype(np.float32), AUDIO_LOG_FLOOR_DB, atol=0.1)

    stats = compute_audio_channel_stats([npy_with, tmp_path / "missing.npy"])
    assert stats["num_files"] == 1
    assert len(stats["mean"]) == AUDIO_NUM_CHANNELS
    assert len(stats["std"]) == AUDIO_NUM_CHANNELS
