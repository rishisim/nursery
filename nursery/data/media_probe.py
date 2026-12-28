"""Probe Databrary MP4 streams (including raw GoPro GPMF) and Redivis IMU timing."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any
import zipfile

GPMF_MARKERS = ("gpmd", "gopro met", "gpmf")
FFMPEG_STREAM_RE = re.compile(
    r"Stream #0:(?P<idx>\d+).*?:\s*(?P<stype>Video|Audio|Data|Subtitle):\s*(?P<codec>[^\s(,]+)(?:\s*\((?P<tag>[^/\s)]+))?",
    re.IGNORECASE,
)


def _detect_gpmf_in_streams(streams: list[dict[str, Any]]) -> bool:
    for st in streams:
        fields = [
            str(st.get("codec_tag_string") or ""),
            str(st.get("codec_name") or ""),
            str(st.get("handler_name") or ""),
            str((st.get("tags") or {}).get("handler_name") or ""),
        ]
        joined = " ".join(fields).lower()
        if any(marker in joined for marker in GPMF_MARKERS):
            return True
    return False


def _find_ffmpeg_bin() -> str | None:
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return exe
    except Exception:
        pass
    return shutil.which("ffmpeg")


def _parse_ffmpeg_stream_tags(stderr_text: str) -> dict[int, dict[str, str]]:
    """Parse per-stream codec name and fourcc tag from `ffmpeg -i` stderr output."""
    parsed: dict[int, dict[str, str]] = {}
    for line in stderr_text.splitlines():
        m = FFMPEG_STREAM_RE.search(line)
        if not m:
            continue
        idx = int(m.group("idx"))
        parsed[idx] = {
            "codec_type": m.group("stype").lower(),
            "codec_name": m.group("codec"),
            "codec_tag_string": (m.group("tag") or "").strip(),
        }
    return parsed


def _probe_stream_tags_via_ffmpeg(video_path: Path) -> dict[int, dict[str, str]]:
    """Fallback fourcc tag reader using `ffmpeg -i` (covers PyAV DataStream where codec_context is None)."""
    ff = _find_ffmpeg_bin()
    if not ff:
        return {}
    try:
        res = subprocess.run(
            [ff, "-hide_banner", "-i", str(video_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        return _parse_ffmpeg_stream_tags(res.stderr or "")
    except Exception:
        return {}


def probe_video_with_ffprobe(video_path: Path, ffprobe_bin: str = "ffprobe") -> dict[str, Any]:
    """Run ffprobe JSON output on a video and extract stream + GPMF summary."""
    cmd = [
        ffprobe_bin,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    raw = json.loads(res.stdout)
    fmt = raw.get("format") or {}
    streams_out: list[dict[str, Any]] = []
    for st in raw.get("streams") or []:
        tags = st.get("tags") or {}
        streams_out.append(
            {
                "index": st.get("index"),
                "codec_type": st.get("codec_type"),
                "codec_name": st.get("codec_name"),
                "codec_tag_string": st.get("codec_tag_string"),
                "width": st.get("width"),
                "height": st.get("height"),
                "pix_fmt": st.get("pix_fmt"),
                "avg_frame_rate": st.get("avg_frame_rate"),
                "sample_rate": st.get("sample_rate"),
                "channels": st.get("channels"),
                "handler_name": tags.get("handler_name"),
            }
        )
    return {
        "probe_backend": "ffprobe",
        "format_name": fmt.get("format_name"),
        "duration_sec": float(fmt["duration"]) if fmt.get("duration") else None,
        "size_bytes": int(fmt["size"]) if fmt.get("size") else video_path.stat().st_size,
        "bit_rate": int(fmt["bit_rate"]) if fmt.get("bit_rate") else None,
        "stream_count": len(streams_out),
        "streams": streams_out,
        "has_gpmf_track": _detect_gpmf_in_streams(streams_out),
    }


def probe_video_with_pyav(video_path: Path) -> dict[str, Any]:
    """Video/audio/data stream probe via PyAV, supplemented by `ffmpeg -i` for data fourcc tags."""
    import av  # type: ignore

    with av.open(str(video_path)) as container:
        streams_out: list[dict[str, Any]] = []
        needs_data_tag_lookup = False
        for st in container.streams:
            cc = getattr(st, "codec_context", None)
            tag_val = getattr(cc, "codec_tag", None) if cc is not None else None
            if isinstance(tag_val, int):
                try:
                    tag_str = tag_val.to_bytes(4, "little").decode("ascii", errors="ignore").strip("\x00")
                except Exception:
                    tag_str = str(tag_val)
            else:
                tag_str = str(tag_val or "")
            meta = dict(st.metadata or {})
            entry: dict[str, Any] = {
                "index": st.index,
                "codec_type": st.type,
                "codec_name": getattr(cc, "name", None) if cc is not None else None,
                "codec_tag_string": tag_str,
                "handler_name": meta.get("handler_name"),
            }
            if st.type == "video" and cc is not None:
                entry["width"] = getattr(cc, "width", None)
                entry["height"] = getattr(cc, "height", None)
                entry["pix_fmt"] = getattr(getattr(cc, "format", None), "name", None)
                entry["avg_frame_rate"] = str(st.average_rate) if st.average_rate else None
            elif st.type == "audio" and cc is not None:
                entry["sample_rate"] = getattr(cc, "sample_rate", None)
                entry["channels"] = getattr(cc, "channels", None)
            elif st.type == "data" and not tag_str:
                needs_data_tag_lookup = True
            streams_out.append(entry)
        dur = (container.duration / 1_000_000.0) if container.duration else None
        fmt_name = container.format.name
        bit_rate = container.bit_rate

    # PyAV 18 exposes DataStream.codec_context as None, dropping fourcc tags like 'gpmd'
    # or 'tmcd'. Supplement from `ffmpeg -i` so GPMF tracks are never missed.
    if needs_data_tag_lookup:
        ff_tags = _probe_stream_tags_via_ffmpeg(video_path)
        for entry in streams_out:
            extra = ff_tags.get(int(entry["index"]))
            if not extra:
                continue
            if not entry.get("codec_tag_string") and extra.get("codec_tag_string"):
                entry["codec_tag_string"] = extra["codec_tag_string"]
            if not entry.get("codec_name") and extra.get("codec_name"):
                entry["codec_name"] = extra["codec_name"]

    return {
        "probe_backend": "pyav",
        "format_name": fmt_name,
        "duration_sec": round(dur, 3) if dur is not None else None,
        "size_bytes": video_path.stat().st_size,
        "bit_rate": bit_rate,
        "stream_count": len(streams_out),
        "streams": streams_out,
        "has_gpmf_track": _detect_gpmf_in_streams(streams_out),
    }


def probe_video(video_path: Path, ffprobe_bin: str | None = None) -> dict[str, Any]:
    """Probe MP4 streams via ffprobe when available, else PyAV (+ ffmpeg data-tag fallback)."""
    candidate = ffprobe_bin or shutil.which("ffprobe")
    if candidate:
        try:
            return probe_video_with_ffprobe(video_path, candidate)
        except Exception:
            pass
    return probe_video_with_pyav(video_path)


def _find_time_column(fieldnames: list[str]) -> str:
    lowered = {name.lower(): name for name in fieldnames}
    for cand in ("timestamp_s", "time_s", "time", "timestamp", "cts", "t", "seconds"):
        if cand in lowered:
            return lowered[cand]
    for name in fieldnames:
        if "time" in name.lower() or "ts" in name.lower():
            return name
    raise KeyError(f"Could not find timestamp column in IMU header: {fieldnames}")


def _looks_like_milliseconds(t_col: str, times: list[float], expected_duration_sec: float | None) -> bool:
    col_l = t_col.lower()
    if col_l == "cts" or col_l.endswith("_ms") or "msec" in col_l or "millis" in col_l:
        return True
    if len(times) >= 2:
        span_raw = times[-1] - times[0]
        if expected_duration_sec and expected_duration_sec > 0 and span_raw > expected_duration_sec * 100.0:
            return True
    return False


def probe_imu_zip(zip_path: Path, expected_duration_sec: float | None = None) -> dict[str, Any]:
    """Inspect a Redivis BabyView IMU zip archive and check sampling rate & timing."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()
        combined_member = next(
            (m for m in members if m.lower().endswith("imu_combined.csv")),
            None,
        )
        member_stems = sorted({Path(m).name for m in members if not m.endswith("/")})
        out: dict[str, Any] = {
            "member_count": len(member_stems),
            "has_imu_combined": combined_member is not None,
            "has_accl": any("accl" in m.lower() for m in member_stems),
            "has_gyro": any("gyro" in m.lower() for m in member_stems),
            "has_grav": any("grav" in m.lower() for m in member_stems),
            "has_cori": any("cori" in m.lower() for m in member_stems),
            "has_iori": any("iori" in m.lower() for m in member_stems),
        }
        if combined_member is None:
            return out

        with zf.open(combined_member, "r") as raw_fp:
            text_fp = io.TextIOWrapper(raw_fp, encoding="utf-8-sig", newline="")
            reader = csv.DictReader(text_fp)
            fieldnames = list(reader.fieldnames or [])
            t_col = _find_time_column(fieldnames)
            times: list[float] = []
            nan_rows = 0
            for row in reader:
                try:
                    t = float(row[t_col])
                    times.append(t)
                except (TypeError, ValueError):
                    nan_rows += 1

    if not times:
        out.update({"row_count": 0, "nan_time_rows": nan_rows})
        return out

    time_unit = "s"
    if _looks_like_milliseconds(t_col, times, expected_duration_sec):
        times = [t / 1000.0 for t in times]
        time_unit = "ms_converted_to_s"

    span = times[-1] - times[0]
    non_monotonic = sum(1 for a, b in zip(times, times[1:]) if b < a)
    est_hz = ((len(times) - 1) / span) if span > 0 else 0.0
    out.update(
        {
            "columns": fieldnames,
            "time_column": t_col,
            "time_unit": time_unit,
            "row_count": len(times),
            "nan_time_rows": nan_rows,
            "start_sec": round(times[0], 4),
            "end_sec": round(times[-1], 4),
            "imu_span_sec": round(span, 3),
            "estimated_hz": round(est_hz, 2),
            "non_monotonic_steps": non_monotonic,
        }
    )
    if expected_duration_sec is not None:
        out["expected_duration_sec"] = round(expected_duration_sec, 3)
        out["duration_diff_sec"] = round(span - expected_duration_sec, 3)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Probe Databrary MP4 (incl. GPMF) and Redivis IMU zip.")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--imu-zip", type=Path, default=None)
    parser.add_argument("--ffprobe-bin", type=str, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)

    result: dict[str, Any] = {"video_probe": probe_video(args.video, ffprobe_bin=args.ffprobe_bin)}
    if args.imu_zip is not None:
        dur = result["video_probe"].get("duration_sec")
        result["imu_probe"] = probe_imu_zip(args.imu_zip, expected_duration_sec=dur)

    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(encoded, encoding="utf-8")
    print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
