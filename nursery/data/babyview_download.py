"""Authenticated downloader for Redivis BabyView IMU zips and Databrary Vol. 1882 files.

Never bypasses access controls and never logs tokens or credentials:
- Redivis raw file downloads require REDIVIS_API_TOKEN (or --redivis-token-file).
- Databrary 2.0 Vol. 1882 downloads require DATABRARY_ACCESS_TOKEN
  (or --databrary-token-file), obtained from an authorized researcher's logged-in
  Databrary browser session (`localStorage.getItem('access_token')`), plus optional
  DATABRARY_REFRESH_TOKEN (`localStorage.getItem('refresh_token')`) for auto-refresh
  during multi-hour downloads.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

REDIVIS_RAW_FILE_URL = "https://redivis.com/api/v1/rawFiles/{file_id}"
DATABRARY_API_BASE = "https://api.databrary.org"
DATABRARY_LINK_RE = re.compile(
    r"https?://(?:www\.|nyu\.)?databrary\.org/volume/(?P<vol>\d+)/(?P<kind>session|folder)/(?P<container>\d+)/file/(?P<asset>\d+)"
)
DATABRARY_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Origin": "https://databrary.org",
    "Referer": "https://databrary.org/",
    "Accept": "application/json",
}


def parse_databrary_link_endpoint(source_link: str) -> str | None:
    """Build the Databrary 2.0 API download-link endpoint for a session or folder file."""
    match = DATABRARY_LINK_RE.search(source_link or "")
    if not match:
        return None
    vol = match.group("vol")
    kind_plural = "sessions" if match.group("kind") == "session" else "folders"
    container = match.group("container")
    asset = match.group("asset")
    return f"{DATABRARY_API_BASE}/volumes/{vol}/{kind_plural}/{container}/files/{asset}/download-link/"


def _normalize_token_text(raw: str) -> str:
    """Strip surrounding whitespace, quotes, and optional 'Bearer ' prefix."""
    text = raw.strip().strip('"').strip("'").strip()
    if text.lower().startswith("bearer "):
        text = text[7:].strip()
    return text


def _normalize_cookie_text(raw: str) -> str:
    """Accept either a raw Cookie header string or a Netscape cookies.txt export."""
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        return ""
    if len(lines) == 1 and "\t" not in lines[0]:
        return lines[0].removeprefix("Cookie:").strip()
    pairs: list[str] = []
    for ln in lines:
        parts = ln.split("\t")
        if len(parts) >= 7:
            domain = parts[0].lower()
            if "databrary" in domain:
                pairs.append(f"{parts[5]}={parts[6]}")
    return "; ".join(pairs)


def read_secret_from_env_or_file(env_name: str, file_path: Path | None) -> str | None:
    """Load and normalize a token or cookie from an environment variable or owner-private file."""
    raw = ""
    if file_path is not None:
        if not file_path.exists():
            return None
        raw = file_path.read_text(encoding="utf-8")
    else:
        raw = os.environ.get(env_name, "")
    if not raw.strip():
        return None
    if "COOKIE" in env_name:
        cleaned = _normalize_cookie_text(raw)
    else:
        cleaned = _normalize_token_text(raw)
    return cleaned or None


def verify_md5(path: Path, expected_hex: str | None = None, expected_base64: str | None = None) -> bool:
    """Verify file MD5 against hex and/or base64 digest."""
    h = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    if expected_hex and h.hexdigest().lower() != expected_hex.strip().lower():
        return False
    if expected_base64:
        got_b64 = base64.b64encode(h.digest()).decode("ascii")
        if got_b64 != expected_base64.strip():
            return False
    return True


def _stream_download(
    url: str,
    dest: Path,
    *,
    headers: dict[str, str],
    reject_html: bool = True,
    timeout: int = 120,
) -> tuple[int, str]:
    """Stream an HTTP GET atomically to dest with 0600 perms, cleaning up partials on error."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".partial")
    req = Request(url, headers=headers)
    try:
        with urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if reject_html and "text/html" in ctype:
                raise PermissionError(
                    f"Received HTML ({ctype}) instead of binary data from {url}; "
                    "authorization token or session is missing or expired."
                )
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "wb") as out:
                while True:
                    buf = resp.read(1024 * 1024)
                    if not buf:
                        break
                    out.write(buf)
        os.replace(tmp, dest)
        os.chmod(dest, 0o600)
        return status, ctype
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def refresh_databrary_access_token(refresh_token: str, *, timeout: int = 30) -> str:
    """Exchange a Databrary 2.0 refresh_token for a fresh access_token."""
    url = f"{DATABRARY_API_BASE}/refresh-token/"
    body = json.dumps({"refresh": refresh_token}).encode("utf-8")
    headers = {**DATABRARY_BROWSER_HEADERS, "Content-Type": "application/json"}
    req = Request(url, data=body, headers=headers, method="POST")
    with urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    new_token = payload.get("access") or payload.get("access_token")
    if not new_token:
        raise PermissionError("Databrary token refresh response did not include an access token.")
    return str(new_token)


def resolve_databrary_presigned_url(
    source_link: str,
    access_token: str,
    *,
    timeout: int = 30,
) -> str:
    """Resolve a Databrary 2.0 file link into a presigned download URL via api.databrary.org."""
    endpoint = parse_databrary_link_endpoint(source_link)
    if not endpoint:
        raise ValueError(f"Cannot parse Databrary 2.0 volume/session|folder/file link: {source_link!r}")
    headers = {
        **DATABRARY_BROWSER_HEADERS,
        "Authorization": f"Bearer {access_token}",
    }
    req = Request(endpoint, headers=headers, method="GET")
    with urlopen(req, timeout=timeout) as resp:
        ctype = (resp.headers.get("Content-Type") or "").lower()
        raw_body = resp.read().decode("utf-8", errors="replace")
        if "json" not in ctype:
            raise PermissionError(
                f"Unexpected non-JSON response ({ctype}) from {endpoint}; check Databrary access_token."
            )
        payload = json.loads(raw_body)
    download_url = payload.get("downloadUrl") or payload.get("download_url") or payload.get("url")
    if not download_url:
        raise PermissionError(
            f"Databrary download-link response missing downloadUrl for {endpoint}: keys={sorted(payload.keys())}"
        )
    return str(download_url)


def download_redivis_imu_zip(
    rec: dict[str, Any],
    imu_dir: Path,
    token: str,
) -> Path:
    """Download one Redivis BabyView IMU zip and verify its MD5 checksum."""
    fname = rec["imu_file_name"]
    file_id = rec["imu_file_id"]
    dest = imu_dir / fname
    if dest.exists() and verify_md5(dest, rec.get("imu_md5_hex"), rec.get("imu_md5_base64")):
        return dest
    url = REDIVIS_RAW_FILE_URL.format(file_id=file_id)
    _stream_download(
        url,
        dest,
        headers={"Authorization": f"Bearer {token}", "User-Agent": "nursery-stage0/1.0"},
        reject_html=True,
    )
    if not verify_md5(dest, rec.get("imu_md5_hex"), rec.get("imu_md5_base64")):
        dest.unlink(missing_ok=True)
        raise IOError(f"MD5 mismatch after downloading Redivis IMU zip: {fname}")
    return dest


def download_databrary_asset(
    source_link: str,
    dest: Path,
    access_token: str,
    *,
    refresh_token: str | None = None,
) -> tuple[Path, str]:
    """Download one Databrary 2.0 Vol. 1882 file, refreshing token once on HTTP 401.

    Returns (dest_path, current_access_token).
    """
    if dest.exists() and dest.stat().st_size > 0:
        return dest, access_token

    token = access_token
    try:
        signed_url = resolve_databrary_presigned_url(source_link, token)
    except HTTPError as exc:
        if exc.code == 401 and refresh_token:
            token = refresh_databrary_access_token(refresh_token)
            signed_url = resolve_databrary_presigned_url(source_link, token)
        else:
            raise PermissionError(
                f"Databrary API error HTTP {exc.code} resolving download link for {dest.name}. "
                "Verify DATABRARY_ACCESS_TOKEN (from localStorage.getItem('access_token')) is fresh."
            ) from exc

    _stream_download(
        signed_url,
        dest,
        headers={"User-Agent": DATABRARY_BROWSER_HEADERS["User-Agent"], "Accept": "*/*"},
        reject_html=True,
    )
    return dest, token


def find_ffmpeg_binary() -> str:
    """Return a working ffmpeg binary path (imageio_ffmpeg bundle or system PATH)."""
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return exe
    except Exception:
        pass
    return "ffmpeg"


def transcode_compact_video(
    src_mp4: Path,
    dst_mp4: Path,
    *,
    height: int = 360,
    fps: int = 15,
    crf: int = 28,
) -> Path:
    """Create a compact MP4 (360p, 15fps, 16kHz mono audio) for Stage 0 storage efficiency."""
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_mp4.with_suffix(".partial.mp4")
    ffmpeg = find_ffmpeg_binary()
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(src_mp4),
        "-vf",
        f"scale=-2:{height},fps={fps}",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        str(crf),
        "-c:a",
        "aac",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-b:a",
        "48k",
        str(tmp),
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        os.replace(tmp, dst_mp4)
        os.chmod(dst_mp4, 0o600)
        return dst_mp4
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download Redivis BabyView IMU zips and Databrary 2.0 Vol. 1882 files.")
    parser.add_argument("--manifest", type=Path, required=True, help="Owner-private stage0_slice_manifest.private.json")
    parser.add_argument("--staging-root", type=Path, required=True, help="Owner-private scratch root")
    parser.add_argument("--redivis-token-file", type=Path, default=None)
    parser.add_argument("--databrary-token-file", type=Path, default=None, help="File with Databrary 2.0 localStorage access_token")
    parser.add_argument("--databrary-refresh-token-file", type=Path, default=None, help="Optional file with Databrary 2.0 refresh_token")
    parser.add_argument("--skip-redivis", action="store_true")
    parser.add_argument("--skip-databrary", action="store_true")
    parser.add_argument("--transcripts-only", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="Download only the first N recordings (e.g. 1 for raw probe)")
    parser.add_argument("--compact-transcode", action="store_true", help="Transcode videos after download and keep raw only for #1")
    args = parser.parse_args(argv)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    recs = manifest["recordings"]
    if args.limit is not None:
        recs = recs[: args.limit]

    imu_dir = args.staging_root / "imu_zips"
    vid_dir = args.staging_root / "videos"
    compact_dir = args.staging_root / "videos_compact"
    transcript_dir = args.staging_root / "transcripts"

    stats: dict[str, Any] = {
        "requested_recordings": len(recs),
        "imu_downloaded": 0,
        "videos_downloaded": 0,
        "videos_reused_compact": 0,
        "transcript_downloaded": False,
        "blocked": [],
    }

    if not args.skip_redivis and not args.transcripts_only:
        token = read_secret_from_env_or_file("REDIVIS_API_TOKEN", args.redivis_token_file)
        if not token:
            stats["blocked"].append("REDIVIS_API_TOKEN missing (needed for /api/v1/rawFiles/{fileId})")
        else:
            for rec in recs:
                download_redivis_imu_zip(rec, imu_dir, token)
                stats["imu_downloaded"] += 1

    if not args.skip_databrary:
        db_token = read_secret_from_env_or_file("DATABRARY_ACCESS_TOKEN", args.databrary_token_file)
        db_refresh = read_secret_from_env_or_file("DATABRARY_REFRESH_TOKEN", args.databrary_refresh_token_file)
        if not db_token:
            stats["blocked"].append(
                "DATABRARY_ACCESS_TOKEN missing (Databrary 2.0 uses Bearer access_token from localStorage.getItem('access_token'))"
            )
        else:
            tr = manifest.get("transcript_asset")
            if tr and tr.get("source_link"):
                _, db_token = download_databrary_asset(
                    tr["source_link"],
                    transcript_dir / tr["file_name"],
                    db_token,
                    refresh_token=db_refresh,
                )
                stats["transcript_downloaded"] = True
            if not args.transcripts_only:
                for idx, rec in enumerate(recs):
                    raw_path = vid_dir / f"{rec['unique_video_id']}.mp4"
                    comp_path = compact_dir / f"{rec['unique_video_id']}.mp4"
                    # On resume with --compact-transcode, never re-download raw MP4s
                    # whose compact version is already staged (except #0 which keeps raw).
                    if args.compact_transcode and idx > 0 and comp_path.exists() and comp_path.stat().st_size > 0:
                        stats["videos_reused_compact"] += 1
                        continue
                    _, db_token = download_databrary_asset(
                        rec["databrary_source_link"],
                        raw_path,
                        db_token,
                        refresh_token=db_refresh,
                    )
                    stats["videos_downloaded"] += 1
                    if args.compact_transcode:
                        if not (comp_path.exists() and comp_path.stat().st_size > 0):
                            transcode_compact_video(raw_path, comp_path)
                        if idx > 0:
                            raw_path.unlink(missing_ok=True)

    print(json.dumps(stats, indent=2, sort_keys=True))
    return 1 if stats["blocked"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
