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
import contextlib
import hashlib
import json
import os
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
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


def inspect_jwt_expiry_seconds(token: str | None, *, now_epoch: float | None = None) -> dict[str, Any]:
    """Inspect only the numeric ``exp`` claim of a JWT without exposing any token or user fields."""
    if not token:
        return {"is_jwt": False, "has_exp": False, "expired": None, "remaining_sec": None}
    parts = token.split(".")
    if len(parts) != 3:
        return {"is_jwt": False, "has_exp": False, "expired": None, "remaining_sec": None}
    try:
        payload_b64 = parts[1] + "=" * (-len(parts[1]) % 4)
        payload = json.loads(base64.urlsafe_b64decode(payload_b64.encode("ascii")).decode("utf-8"))
    except Exception:  # noqa: BLE001
        return {"is_jwt": False, "has_exp": False, "expired": None, "remaining_sec": None}
    exp_val = payload.get("exp")
    if not isinstance(exp_val, int | float):
        return {"is_jwt": True, "has_exp": False, "expired": None, "remaining_sec": None}
    now = float(time.time() if now_epoch is None else now_epoch)
    rem = round(float(exp_val) - now, 1)
    return {
        "is_jwt": True,
        "has_exp": True,
        "expired": rem <= 0.0,
        "remaining_sec": rem,
    }


def classify_download_exception(exc: BaseException, *, stage: str = "download") -> str:
    """Return a DMSP-safe error code bucket (zero URLs, tokens, paths, or recording IDs)."""
    if isinstance(exc, HTTPError):
        return f"HTTP_{int(exc.code)}@{stage}"
    return f"{type(exc).__name__}@{stage}"


def _atomic_write_secret(path: Path | None, secret: str) -> None:
    """Persist a refreshed token atomically with strict 0o600 permissions if path is provided."""
    if path is None or not secret:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".partial")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(secret + "\n")
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except OSError:
        pass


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


def refresh_databrary_access_token(
    refresh_token: str,
    *,
    timeout: int = 30,
    max_attempts: int = 3,
) -> tuple[str, str | None]:
    """Exchange a Databrary 2.0 refresh_token for a fresh access_token (with transient-error retry)."""
    url = f"{DATABRARY_API_BASE}/refresh-token/"
    body = json.dumps({"refresh": refresh_token}).encode("utf-8")
    headers = {**DATABRARY_BROWSER_HEADERS, "Content-Type": "application/json"}
    last_exc: Exception | None = None
    for attempt in range(max(1, int(max_attempts))):
        try:
            req = Request(url, data=body, headers=headers, method="POST")
            with urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            new_token = payload.get("access") or payload.get("access_token")
            if not new_token:
                raise PermissionError("Databrary token refresh response did not include an access token.")
            new_refresh = payload.get("refresh") or payload.get("refresh_token")
            return str(new_token), (str(new_refresh) if new_refresh else None)
        except HTTPError as exc:
            last_exc = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < max_attempts:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
        except OSError as exc:
            last_exc = exc
            if attempt + 1 < max_attempts:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
    assert last_exc is not None
    raise last_exc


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
        raise OSError(f"MD5 mismatch after downloading Redivis IMU zip: {fname}")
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
            token, _ = refresh_databrary_access_token(refresh_token)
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
    except Exception:  # noqa: BLE001, S110
        pass
    return "ffmpeg"


def transcode_compact_video(
    src_mp4: Path,
    dst_mp4: Path,
    *,
    height: int = 360,
    fps: int = 15,
    crf: int = 28,
    threads: int = 2,
) -> Path:
    """Create a compact MP4 (360p, 15fps, 16kHz mono audio) for storage efficiency."""
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_mp4.with_suffix(".partial.mp4")
    ffmpeg = find_ffmpeg_binary()
    cmd = [
        ffmpeg,
        "-y",
        "-threads",
        str(threads),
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
        "-threads",
        str(threads),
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


class _DatabraryTokenBox:
    """Thread-safe holder for Databrary 2.0 access/refresh tokens during parallel downloads."""

    def __init__(
        self,
        access_token: str,
        refresh_token: str | None = None,
        *,
        access_token_file: Path | None = None,
        refresh_token_file: Path | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._access = access_token
        self._refresh = refresh_token
        self._access_file = access_token_file
        self._refresh_file = refresh_token_file
        self._min_remaining_sec = 300.0

    def _do_refresh_locked(self) -> str:
        if not self._refresh:
            raise PermissionError("Databrary access_token expired and no refresh_token was provided.")
        new_access, new_refresh = refresh_databrary_access_token(self._refresh)
        self._access = new_access
        _atomic_write_secret(self._access_file, new_access)
        if new_refresh:
            self._refresh = new_refresh
            _atomic_write_secret(self._refresh_file, new_refresh)
        return self._access

    def get(self) -> str:
        with self._lock:
            if self._refresh and self._min_remaining_sec > 0.0:
                jwt_info = inspect_jwt_expiry_seconds(self._access)
                rem = jwt_info.get("remaining_sec")
                if jwt_info.get("expired") is True or (
                    isinstance(rem, int | float) and float(rem) < self._min_remaining_sec
                ):
                    with contextlib.suppress(Exception):
                        return self._do_refresh_locked()
            return self._access

    def refresh_if_stale(self, failed_token: str) -> str:
        with self._lock:
            if self._access != failed_token:
                return self._access
            return self._do_refresh_locked()


def _download_databrary_with_retry(
    source_link: str,
    dest: Path,
    token_box: _DatabraryTokenBox,
    *,
    max_attempts: int = 3,
) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    last_exc: Exception | None = None
    last_stage = "download"
    for attempt in range(max_attempts):
        tok = token_box.get()
        stage = "resolve_link"
        try:
            signed_url = resolve_databrary_presigned_url(source_link, tok)
            stage = "stream_asset"
            _stream_download(
                signed_url,
                dest,
                headers={"User-Agent": DATABRARY_BROWSER_HEADERS["User-Agent"], "Accept": "*/*"},
                reject_html=True,
            )
            return dest
        except HTTPError as exc:
            last_exc = exc
            last_stage = stage
            if exc.code == 401 and stage == "resolve_link":
                try:
                    stage = "refresh_token"
                    token_box.refresh_if_stale(tok)
                    continue
                except Exception as ref_exc:
                    ref_exc._nursery_stage = f"HTTP_401_then_{classify_download_exception(ref_exc, stage=stage)}"  # type: ignore[attr-defined]
                    raise ref_exc from exc
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < max_attempts:
                time.sleep(2.0 * (attempt + 1))
                continue
            exc._nursery_stage = stage  # type: ignore[attr-defined]
            raise
        except Exception as exc:
            last_exc = exc
            last_stage = stage
            if attempt + 1 < max_attempts:
                time.sleep(2.0 * (attempt + 1))
                continue
            exc._nursery_stage = stage  # type: ignore[attr-defined]
            raise
    assert last_exc is not None
    last_exc._nursery_stage = last_stage  # type: ignore[attr-defined]
    raise last_exc


def probe_databrary_tier_one(
    *,
    recordings: list[dict[str, Any]],
    staging_root: Path,
    probe_tier: str,
    access_token: str | None,
    refresh_token: str | None,
    access_token_file: Path | None = None,
    refresh_token_file: Path | None = None,
    download_one: bool = True,
) -> dict[str, Any]:
    """Safely diagnose Databrary HTTP status on 1 uncached recording in ``probe_tier`` (DMSP #15815).

    Emits strictly aggregate tier counts, token expiry state, and per-stage HTTP status
    codes — zero tokens, URLs, filenames, or participant/recording identifiers.
    """
    compact_dir = staging_root / "videos_compact"
    vid_dir = staging_root / "videos"
    tier_recs = [r for r in recordings if str(r.get("prefix_tier") or "") == probe_tier]
    uncached: list[dict[str, Any]] = []
    cached_count = 0
    for rec in tier_recs:
        comp_path = compact_dir / f"{rec['unique_video_id']}.mp4"
        if comp_path.is_file() and comp_path.stat().st_size > 0:
            cached_count += 1
        else:
            uncached.append(rec)

    report: dict[str, Any] = {
        "probe_tier": probe_tier,
        "tier_total_recordings": len(tier_recs),
        "tier_cached_compact": cached_count,
        "tier_missing_compact": len(uncached),
        "has_access_token": bool(access_token),
        "has_refresh_token": bool(refresh_token),
        "access_token_jwt": inspect_jwt_expiry_seconds(access_token),
        "refresh_token_jwt": inspect_jwt_expiry_seconds(refresh_token),
        "stages": {},
    }
    if not uncached:
        report["status"] = "tier_already_complete"
        return report
    if not access_token:
        report["status"] = "blocked_missing_access_token"
        return report

    target = uncached[0]
    source_link = str(target.get("databrary_source_link") or "")
    if parse_databrary_link_endpoint(source_link) is None:
        report["status"] = "invalid_source_link_format"
        return report

    cur_access = access_token
    signed_url: str | None = None
    try:
        signed_url = resolve_databrary_presigned_url(source_link, cur_access)
        report["stages"]["resolve_link"] = "HTTP_200"
    except HTTPError as exc:
        report["stages"]["resolve_link"] = f"HTTP_{int(exc.code)}"
        if exc.code == 401 and refresh_token:
            try:
                new_acc, new_ref = refresh_databrary_access_token(refresh_token)
                report["stages"]["refresh_token"] = "HTTP_200"
                cur_access = new_acc
                _atomic_write_secret(access_token_file, new_acc)
                if new_ref:
                    _atomic_write_secret(refresh_token_file, new_ref)
                signed_url = resolve_databrary_presigned_url(source_link, cur_access)
                report["stages"]["resolve_link_after_refresh"] = "HTTP_200"
            except Exception as ref_exc:  # noqa: BLE001
                report["stages"]["refresh_token"] = classify_download_exception(ref_exc, stage="refresh")
                report["status"] = "failed_auth_refresh"
                return report
        else:
            report["status"] = f"failed_resolve_HTTP_{int(exc.code)}"
            return report
    except Exception as exc:  # noqa: BLE001
        report["stages"]["resolve_link"] = classify_download_exception(exc, stage="resolve_link")
        report["status"] = "failed_resolve"
        return report

    if not download_one or signed_url is None:
        report["status"] = "resolve_ok_download_skipped"
        return report

    raw_path = vid_dir / f"{target['unique_video_id']}.mp4"
    comp_path = compact_dir / f"{target['unique_video_id']}.mp4"
    try:
        http_code, _ = _stream_download(
            signed_url,
            raw_path,
            headers={"User-Agent": DATABRARY_BROWSER_HEADERS["User-Agent"], "Accept": "*/*"},
            reject_html=True,
        )
        report["stages"]["stream_asset"] = f"HTTP_{int(http_code)}"
        raw_bytes = int(raw_path.stat().st_size)
        transcode_compact_video(raw_path, comp_path, threads=2)
        comp_bytes = int(comp_path.stat().st_size)
        raw_path.unlink(missing_ok=True)
        report["stages"]["transcode_compact"] = "ok"
        report["probed_raw_mb"] = round(raw_bytes / (1024.0 * 1024.0), 2)
        report["probed_compact_mb"] = round(comp_bytes / (1024.0 * 1024.0), 2)
        report["status"] = "ok_downloaded_and_transcoded_1_video"
    except Exception as exc:  # noqa: BLE001
        raw_path.unlink(missing_ok=True)
        report["stages"]["stream_or_transcode"] = classify_download_exception(exc, stage="stream")
        report["status"] = "failed_stream_or_transcode"
    return report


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
    parser.add_argument("--prefix-tier", type=str, default=None, help="Filter manifest to cumulative prefix tier (10%%, 25%%, 50%%, 100%%)")
    parser.add_argument("--probe-tier", type=str, default=None, help="Run a safe DMSP-compliant 1-video HTTP diagnostic probe on a tier (e.g. 50%%)")
    parser.add_argument("--compact-transcode", action="store_true", help="Transcode videos after download and keep raw only for #1")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent download/transcode workers (e.g. 4 on compute node)")
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Return exit code 0 even when individual asset downloads fail (default fails non-zero so Slurm afterok chains stop).",
    )
    args = parser.parse_args(argv)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    all_recs = list(manifest["recordings"])

    if args.probe_tier is not None:
        db_token = read_secret_from_env_or_file("DATABRARY_ACCESS_TOKEN", args.databrary_token_file)
        db_refresh = read_secret_from_env_or_file("DATABRARY_REFRESH_TOKEN", args.databrary_refresh_token_file)
        probe_report = probe_databrary_tier_one(
            recordings=all_recs,
            staging_root=args.staging_root,
            probe_tier=args.probe_tier,
            access_token=db_token,
            refresh_token=db_refresh,
            access_token_file=args.databrary_token_file,
            refresh_token_file=args.databrary_refresh_token_file,
            download_one=True,
        )
        print(json.dumps(probe_report, indent=2, sort_keys=True))
        return 0 if str(probe_report.get("status", "")).startswith(("ok_", "tier_already_complete")) else 1

    recs = all_recs
    if args.prefix_tier is not None:
        from nursery.data.stretch_dataset import allowed_prefix_tiers

        tiers = allowed_prefix_tiers(args.prefix_tier)
        if tiers is not None:
            recs = [r for r in recs if r.get("prefix_tier") in tiers]
    if args.limit is not None:
        recs = recs[: args.limit]

    imu_dir = args.staging_root / "imu_zips"
    vid_dir = args.staging_root / "videos"
    compact_dir = args.staging_root / "videos_compact"
    transcript_dir = args.staging_root / "transcripts"
    workers = max(1, int(args.workers))

    stats: dict[str, Any] = {
        "requested_recordings": len(recs),
        "imu_downloaded": 0,
        "imu_errors": 0,
        "videos_downloaded": 0,
        "videos_reused_compact": 0,
        "video_errors": 0,
        "video_error_codes": {},
        "transcript_downloaded": False,
        "blocked": [],
    }

    if not args.skip_redivis and not args.transcripts_only:
        token = read_secret_from_env_or_file("REDIVIS_API_TOKEN", args.redivis_token_file)
        if not token:
            stats["blocked"].append("REDIVIS_API_TOKEN missing (needed for /api/v1/rawFiles/{fileId})")
        else:
            def _fetch_imu(rec: dict[str, Any]) -> bool:
                for attempt in range(3):
                    try:
                        download_redivis_imu_zip(rec, imu_dir, token)
                        return True
                    except Exception:  # noqa: BLE001
                        if attempt < 2:
                            time.sleep(2.0 * (attempt + 1))
                return False

            if workers == 1:
                for rec in recs:
                    if _fetch_imu(rec):
                        stats["imu_downloaded"] += 1
                    else:
                        stats["imu_errors"] += 1
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futs = [pool.submit(_fetch_imu, rec) for rec in recs]
                    for fut in as_completed(futs):
                        if fut.result():
                            stats["imu_downloaded"] += 1
                        else:
                            stats["imu_errors"] += 1

    if not args.skip_databrary:
        db_token = read_secret_from_env_or_file("DATABRARY_ACCESS_TOKEN", args.databrary_token_file)
        db_refresh = read_secret_from_env_or_file("DATABRARY_REFRESH_TOKEN", args.databrary_refresh_token_file)
        if not db_token:
            stats["blocked"].append(
                "DATABRARY_ACCESS_TOKEN missing (Databrary 2.0 uses Bearer access_token from localStorage.getItem('access_token'))"
            )
        else:
            token_box = _DatabraryTokenBox(
                db_token,
                db_refresh,
                access_token_file=args.databrary_token_file,
                refresh_token_file=args.databrary_refresh_token_file,
            )
            # Proactively refresh on main thread before spawning workers if JWT is expired or <5 min from expiry.
            jwt_info = inspect_jwt_expiry_seconds(token_box.get())
            if db_refresh and (
                jwt_info.get("expired") is True
                or (isinstance(jwt_info.get("remaining_sec"), int | float) and float(jwt_info["remaining_sec"]) < 300.0)
            ):
                token_box.refresh_if_stale(token_box.get())
            tr = manifest.get("transcript_asset")
            if tr and tr.get("source_link"):
                _download_databrary_with_retry(
                    tr["source_link"],
                    transcript_dir / tr["file_name"],
                    token_box,
                )
                stats["transcript_downloaded"] = True

            if not args.transcripts_only:
                def _record_video_outcome(outcome: str) -> None:
                    if outcome == "reused":
                        stats["videos_reused_compact"] += 1
                    elif outcome == "downloaded":
                        stats["videos_downloaded"] += 1
                    else:
                        stats["video_errors"] += 1
                        code = outcome.removeprefix("error:")
                        err_map = stats["video_error_codes"]
                        err_map[code] = int(err_map.get(code, 0)) + 1

                def _fetch_video(idx: int, rec: dict[str, Any]) -> str:
                    raw_path = vid_dir / f"{rec['unique_video_id']}.mp4"
                    comp_path = compact_dir / f"{rec['unique_video_id']}.mp4"
                    if args.compact_transcode and idx > 0 and comp_path.exists() and comp_path.stat().st_size > 0:
                        return "reused"
                    try:
                        _download_databrary_with_retry(rec["databrary_source_link"], raw_path, token_box)
                        if args.compact_transcode:
                            if not (comp_path.exists() and comp_path.stat().st_size > 0):
                                transcode_compact_video(raw_path, comp_path, threads=2)
                            if idx > 0:
                                raw_path.unlink(missing_ok=True)
                        return "downloaded"
                    except Exception as exc:  # noqa: BLE001
                        raw_path.unlink(missing_ok=True)
                        stage = str(getattr(exc, "_nursery_stage", "download"))
                        if stage.startswith("HTTP_401_then_"):
                            return f"error:{stage}"
                        return f"error:{classify_download_exception(exc, stage=stage)}"

                if workers == 1:
                    for idx, rec in enumerate(recs):
                        _record_video_outcome(_fetch_video(idx, rec))
                else:
                    tier_totals: dict[str, int] = {}
                    tier_done: dict[str, int] = {}
                    tier_announced: set[str] = set()
                    for rec in recs:
                        t_name = str(rec.get("prefix_tier") or "")
                        if t_name:
                            tier_totals[t_name] = tier_totals.get(t_name, 0) + 1
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        fut_to_tier = {
                            pool.submit(_fetch_video, idx, rec): str(rec.get("prefix_tier") or "")
                            for idx, rec in enumerate(recs)
                        }
                        for done_cnt, fut in enumerate(as_completed(fut_to_tier), start=1):
                            res = fut.result()
                            t_name = fut_to_tier[fut]
                            _record_video_outcome(res)
                            if t_name:
                                tier_done[t_name] = tier_done.get(t_name, 0) + 1
                                if tier_done[t_name] == tier_totals[t_name] and t_name not in tier_announced:
                                    tier_announced.add(t_name)
                                    print(
                                        f"[prefix tier complete] {t_name} ({tier_done[t_name]} videos; "
                                        f"overall {done_cnt}/{len(recs)}, errors={stats['video_errors']})",
                                        flush=True,
                                    )
                            if done_cnt % 50 == 0 or done_cnt == len(recs):
                                print(
                                    f"[download progress] {done_cnt}/{len(recs)} "
                                    f"(downloaded={stats['videos_downloaded']}, reused={stats['videos_reused_compact']}, errors={stats['video_errors']})",
                                    flush=True,
                                )

    print(json.dumps(stats, indent=2, sort_keys=True))
    if stats["blocked"]:
        return 1
    if not args.allow_partial and (int(stats["imu_errors"]) > 0 or int(stats["video_errors"]) > 0):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
