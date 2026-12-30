"""Idempotent downloader and converter for public Stage 1 & Stage 2 evaluation benchmarks.

Stages public third-party evaluation datasets into an owner-private benchmark root
(default on Juno: ``/scratch/juno/$USER/eval_benchmarks``) with ``0o700``/``0o600``
permissions, atomic ``.ready.json`` markers, and structural/geometric sanity checks:

Stage 1 (Unplugged Vision & World Dynamics):
- ``tapvid_davis``: Official DeepMind TAP-Vid-DAVIS pickle (30 videos).
- ``stereo_depth``: Official BabyZWM / UniQA-3D stereo relative depth pairs (164 pairs).
- ``spelke_bench``: Official Stanford NeuroAI SpelkeBench segmentation HDF5 (~500 images).
- ``intuitive_physics``: Official BabyZWM 5-category x 20-pair x 8-seed physics benchmark.
- ``nyuv2``: Official Silberman et al. (ECCV 2012) 1,449-image NYUv2 (795 train / 654 test)
  with room-level ``scene_id`` and upright floor-vs-ceiling depth orientation verification.

Stage 2 (Language Grounding & Grammar Safety):
- ``machine_devbench``: Official EgoBabyVLM Machine-DevBench (Lexical + Grammatical, 2 styles).
- ``zorro``: Official Zorro 13 grammatical phenomena converted to BLiMP-style JSONL.
- ``ltswap``: Official EgoBabyVLM LongTail-Swap & VP-Swap pair files (incl. ``babyview/``).
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import struct
import subprocess
import tarfile
import time
import urllib.request
import zipfile
import zlib
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from nursery.eval.probes import atomic_write_jsonl, atomic_write_text

ALL_BENCHMARKS: tuple[str, ...] = (
    "tapvid_davis",
    "stereo_depth",
    "spelke_bench",
    "intuitive_physics",
    "nyuv2",
    "machine_devbench",
    "zorro",
    "ltswap",
)

TAPVID_URL = "https://storage.googleapis.com/dm-tapnet/tapvid_davis.zip"
SPELKE_URL = "https://storage.googleapis.com/stanford_neuroai_models/SpelkeNet/SpelkeBench/final_dataset.h5"
NYU_MAT_URL = "http://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat"
NYU_SPLITS_URL = "http://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat"
MACHINE_DEVBENCH_URL = "https://github.com/facebookresearch/egobabyvlm/releases/download/Eval-Data/MachineDevBench.tar"
LTSWAP_URL = "https://github.com/facebookresearch/egobabyvlm/releases/download/Eval-Data/LTSwap.tar"
ZORRO_REPO_URL = "https://github.com/phueb/Zorro.git"
HF_STEREO_DEPTH_REPO = "awwkl/zwm-stereo-depth-eval"
HF_PHYSICS_REPO = "awwkl/zwm-intuitive-physics"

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

LTSWAP_EXPECTED_FILES: tuple[str, ...] = (
    "wordswap_pairs.txt",
    "agrswap_pairs.txt",
    "inflswap_pairs.txt",
    "vp_swap_combined_pairs.txt",
)


def _mkdir_private(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass
    return path


def _enforce_private_tree(root: Path) -> None:
    """Ensure ``root`` and all nested dirs/files have strict ``0o700``/``0o600`` permissions."""
    if not root.exists():
        return
    try:
        os.chmod(root, 0o700 if root.is_dir() else 0o600)
    except OSError:
        pass
    if root.is_dir():
        for dirpath, dirnames, filenames in os.walk(root):
            dp = Path(dirpath)
            for dname in dirnames:
                p = dp / dname
                if not p.is_symlink():
                    try:
                        os.chmod(p, 0o700)
                    except OSError:
                        pass
            for fname in filenames:
                p = dp / fname
                if not p.is_symlink():
                    try:
                        os.chmod(p, 0o600)
                    except OSError:
                        pass


def _extract_tar_private_fresh(tar_path: Path, dest_dir: Path) -> None:
    """Extract regular files from ``tar_path`` into ``dest_dir`` with ``0o700``/``0o600`` and fresh creation mtimes.

    Streaming member bytes into newly created ``0o600`` files (rather than restoring
    months-old archive ``mtime``s and ``0o755`` modes via ``extractall``) prevents
    HPC 30-day scratch reapers from immediately purging newly downloaded archives on
    Night 1 while enforcing path-traversal safety and owner-private modes.
    """
    base_resolved = _mkdir_private(dest_dir).resolve()
    with tarfile.open(tar_path, "r:*") as tf:
        for member in tf.getmembers():
            rel = Path(member.name)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Unsafe path in tar archive: {member.name!r}")
            target = (base_resolved / rel).resolve()
            if target != base_resolved and base_resolved not in target.parents:
                raise ValueError(f"Tar member escapes destination root: {member.name!r}")
            if member.isdir():
                _mkdir_private(target)
            elif member.isfile():
                _mkdir_private(target.parent)
                src = tf.extractfile(member)
                if src is None:
                    continue
                fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                with src, os.fdopen(fd, "wb") as dst:
                    os.fchmod(dst.fileno(), 0o600)
                    shutil.copyfileobj(src, dst)


def _download_file(url: str, dest: Path) -> None:
    _mkdir_private(dest.parent)
    tmp = dest.parent / f".{dest.name}.{os.getpid()}.partial"
    try:
        if shutil.which("curl"):
            subprocess.run(
                ["curl", "-fSL", "--retry", "3", "--retry-delay", "2", "-o", str(tmp), url],
                check=True,
            )
        else:
            urllib.request.urlretrieve(url, tmp)  # noqa: S310
        os.chmod(tmp, 0o600)
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _write_ready(bench_dir: Path, payload: dict[str, Any]) -> dict[str, Any]:
    atomic_write_text(bench_dir / ".ready.json", json.dumps(payload, indent=2, sort_keys=True) + "\n", mode=0o600)
    return payload


def _read_ready(bench_dir: Path) -> dict[str, Any] | None:
    marker = bench_dir / ".ready.json"
    if not marker.is_file():
        return None
    try:
        return json.loads(marker.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def parse_matlab_v5_int_vectors(raw: bytes) -> dict[str, np.ndarray]:
    """Parse 1D numeric arrays from a MATLAB v5 ``.mat`` file (zero scipy dependency)."""
    if len(raw) < 128 or not raw.startswith(b"MATLAB 5.0"):
        raise ValueError("Invalid MATLAB v5 header")
    dtype_map: dict[int, Any] = {
        1: np.int8,
        2: np.uint8,
        3: np.int16,
        4: np.uint16,
        5: np.int32,
        6: np.uint32,
        9: np.float64,
    }
    pos = 128
    arrays: dict[str, np.ndarray] = {}
    while pos + 8 <= len(raw):
        tag_type, nbytes = struct.unpack("<II", raw[pos : pos + 8])
        chunk = raw[pos + 8 : pos + 8 + nbytes]
        pos += 8 + (nbytes if tag_type == 15 else ((nbytes + 7) & ~7))
        if tag_type == 15:  # miCOMPRESSED
            chunk = zlib.decompress(chunk)
            if len(chunk) < 8:
                continue
            tag_type, nbytes = struct.unpack("<II", chunk[:8])
            chunk = chunk[8 : 8 + nbytes]
        if tag_type != 14:  # miMATRIX
            continue
        p = 0
        elems: list[tuple[int, bytes]] = []
        while p + 8 <= len(chunk):
            et, el = struct.unpack("<II", chunk[p : p + 8])
            if (et >> 16) != 0:
                el = et >> 16
                et = et & 0xFFFF
                edata = chunk[p + 4 : p + 4 + el]
                p += 8
            else:
                edata = chunk[p + 8 : p + 8 + el]
                p += 8 + ((el + 7) & ~7)
            elems.append((et, edata))
        if len(elems) < 4:
            continue
        name = elems[2][1].decode("ascii", errors="ignore").strip("\x00")
        val_t, val_b = elems[3]
        if name and val_t in dtype_map:
            arrays[name] = np.frombuffer(val_b, dtype=dtype_map[val_t]).astype(np.int64, copy=True)
    return arrays


def prepare_tapvid_davis(root: Path, *, force: bool = False) -> dict[str, Any]:
    bench_dir = _mkdir_private(root / "tapvid_davis")
    pkl_path = bench_dir / "tapvid_davis.pkl"
    cached = _read_ready(bench_dir)
    if cached is not None and pkl_path.is_file() and not force:
        return {"status": "reused", **cached}

    zip_tmp = bench_dir / "_tapvid_davis.zip"
    try:
        _download_file(TAPVID_URL, zip_tmp)
        with zipfile.ZipFile(zip_tmp, "r") as zf:
            pkl_member = next((m for m in zf.namelist() if m.endswith("tapvid_davis.pkl")), None)
            if pkl_member is None:
                raise RuntimeError("tapvid_davis.pkl not found inside tapvid_davis.zip")
            tmp_pkl = bench_dir / f".tapvid_davis.pkl.{os.getpid()}.partial"
            with zf.open(pkl_member) as src, tmp_pkl.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            os.chmod(tmp_pkl, 0o600)
            os.replace(tmp_pkl, pkl_path)
    finally:
        zip_tmp.unlink(missing_ok=True)

    with pkl_path.open("rb") as fh:
        data = pickle.load(fh)
    n_videos = len(data)
    n_points = sum(int(v["points"].shape[0]) for v in data.values())
    if n_videos < 1:
        raise RuntimeError("tapvid_davis.pkl contained 0 videos")
    meta = _write_ready(
        bench_dir,
        {"benchmark": "tapvid_davis", "path": str(pkl_path), "n_videos": n_videos, "n_trajectories": n_points},
    )
    return {"status": "built", **meta}


def _hf_snapshot_download_resilient(
    repo_id: str,
    local_dir: Path,
    *,
    cache_dir: Path | None = None,
) -> None:
    """Download an HF dataset without Xet per-file token rate-limit spikes (retries + git fallback)."""
    from huggingface_hub import snapshot_download

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                local_dir=str(local_dir),
                cache_dir=str(cache_dir) if cache_dir else None,
                max_workers=2,
            )
            return
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if "429" in str(exc) and attempt < 2:
                time.sleep(15 * (attempt + 1))
                continue
            break

    # Fallback: single git packfile + LFS clone if HF Hub HTTP API is rate-limited.
    if shutil.which("git"):
        tmp_clone = local_dir.parent / f".{local_dir.name}_git_{os.getpid()}"
        shutil.rmtree(tmp_clone, ignore_errors=True)
        try:
            subprocess.run(
                ["git", "clone", "--depth=1", f"https://huggingface.co/datasets/{repo_id}", str(tmp_clone)],
                check=True,
            )
            shutil.rmtree(tmp_clone / ".git", ignore_errors=True)
            _mkdir_private(local_dir)
            for item in tmp_clone.iterdir():
                dst = local_dir / item.name
                if dst.exists():
                    if dst.is_dir():
                        shutil.rmtree(dst)
                    else:
                        dst.unlink()
                shutil.move(str(item), str(dst))
            return
        finally:
            shutil.rmtree(tmp_clone, ignore_errors=True)

    assert last_exc is not None
    raise last_exc


def prepare_stereo_depth(root: Path, *, force: bool = False, keep_hf_cache: Path | None = None) -> dict[str, Any]:
    bench_dir = _mkdir_private(root / "stereo_depth")
    cached = _read_ready(bench_dir)
    if (
        cached is not None
        and Path(cached.get("dataset_json", "")).is_file()
        and any(Path(cached.get("frames_dir", "")).glob("*.png"))
        and not force
    ):
        return {"status": "reused", **cached}

    _hf_snapshot_download_resilient(HF_STEREO_DEPTH_REPO, bench_dir, cache_dir=keep_hf_cache)
    candidates = [bench_dir / "stereo_depth" / "dataset.json", bench_dir / "dataset.json"]
    ds_json = next((p for p in candidates if p.is_file()), None)
    if ds_json is None:
        raise FileNotFoundError("dataset.json not found in downloaded stereo_depth dataset")
    frames_dir = ds_json.parent / "frames"
    entries = json.loads(ds_json.read_text(encoding="utf-8"))
    if not entries or not (frames_dir / entries[0]["query_frame_file"]).is_file():
        raise RuntimeError("stereo_depth frames missing after snapshot_download")
    n_pairs = sum(1 for e in entries if str(e.get("uid", "")).endswith("_point0"))
    meta = _write_ready(
        bench_dir,
        {
            "benchmark": "stereo_depth",
            "dataset_json": str(ds_json),
            "frames_dir": str(frames_dir),
            "n_entries": len(entries),
            "n_pairs": n_pairs,
        },
    )
    return {"status": "built", **meta}


def prepare_spelke_bench(root: Path, *, force: bool = False) -> dict[str, Any]:
    import h5py

    bench_dir = _mkdir_private(root / "spelke_bench")
    h5_path = bench_dir / "spelke_bench.h5"
    cached = _read_ready(bench_dir)
    if cached is not None and h5_path.is_file() and not force:
        return {"status": "reused", **cached}

    _download_file(SPELKE_URL, h5_path)
    with h5py.File(h5_path, "r") as hf:
        keys = sorted(hf.keys())
        if not keys:
            raise RuntimeError("spelke_bench.h5 contains 0 image groups")
        first = hf[keys[0]]
        if "rgb" not in first or "segment" not in first:
            raise RuntimeError("spelke_bench.h5 missing required 'rgb' or 'segment' dataset")
    meta = _write_ready(
        bench_dir,
        {"benchmark": "spelke_bench", "path": str(h5_path), "n_images": len(keys)},
    )
    return {"status": "built", **meta}


def prepare_intuitive_physics(root: Path, *, force: bool = False, keep_hf_cache: Path | None = None) -> dict[str, Any]:
    import csv

    bench_dir = _mkdir_private(root / "intuitive_physics")
    ann_csv = bench_dir / "annotations.csv"
    cached = _read_ready(bench_dir)
    if (
        cached is not None
        and ann_csv.is_file()
        and any((bench_dir / "keyframes").rglob("frame_02.png"))
        and not force
    ):
        return {"status": "reused", **cached}

    _hf_snapshot_download_resilient(HF_PHYSICS_REPO, bench_dir, cache_dir=keep_hf_cache)
    if not ann_csv.is_file():
        raise FileNotFoundError("annotations.csv missing in downloaded intuitive_physics dataset")
    with ann_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise RuntimeError("intuitive_physics annotations.csv has 0 rows")
    sample = rows[0]
    f2 = bench_dir / "keyframes" / sample["category"] / sample["video_id"] / "frame_02.png"
    f3 = bench_dir / "keyframes" / sample["category"] / sample["video_id"] / "frame_03.png"
    if not (f2.is_file() and f3.is_file()):
        raise RuntimeError("intuitive_physics keyframe PNGs missing")
    meta = _write_ready(
        bench_dir,
        {"benchmark": "intuitive_physics", "dataset_dir": str(bench_dir), "n_pairs": len(rows)},
    )
    return {"status": "built", **meta}


def _decode_h5_char_ref(hf: Any, ref: Any) -> str:
    arr = np.asarray(hf[ref]).reshape(-1)
    return "".join(chr(int(c)) for c in arr if int(c) > 0).strip()


def prepare_nyuv2(root: Path, *, force: bool = False) -> dict[str, Any]:
    import h5py

    bench_dir = _mkdir_private(root / "nyuv2")
    manifest_path = bench_dir / "manifest.jsonl"
    cached = _read_ready(bench_dir)
    if (
        cached is not None
        and manifest_path.is_file()
        and (bench_dir / "rgb" / "nyu_0000.png").is_file()
        and (bench_dir / "depth" / "nyu_0000.npy").is_file()
        and not force
    ):
        return {"status": "reused", **cached}

    rgb_dir = _mkdir_private(bench_dir / "rgb")
    depth_dir = _mkdir_private(bench_dir / "depth")
    splits_tmp = bench_dir / "_splits.mat"
    mat_tmp = bench_dir / "_nyu_depth_v2_labeled.mat"
    try:
        _download_file(NYU_SPLITS_URL, splits_tmp)
        splits = parse_matlab_v5_int_vectors(splits_tmp.read_bytes())
        train_zero = {int(i) - 1 for i in splits["trainNdxs"].tolist()}
        test_zero = {int(i) - 1 for i in splits["testNdxs"].tolist()}
        if len(train_zero) != 795 or len(test_zero) != 654 or not train_zero.isdisjoint(test_zero):
            raise RuntimeError(
                f"Unexpected NYUv2 split counts: train={len(train_zero)}, test={len(test_zero)}"
            )

        _download_file(NYU_MAT_URL, mat_tmp)
        records: list[dict[str, Any]] = []
        top_depths: list[float] = []
        bot_depths: list[float] = []

        with h5py.File(mat_tmp, "r") as hf:
            images_ds = hf["images"]
            depths_ds = hf["depths"]
            n_total = int(images_ds.shape[0])
            scenes_ds = hf["scenes"] if "scenes" in hf else None
            scene_refs = np.asarray(scenes_ds).reshape(-1) if scenes_ds is not None else None

            for idx in range(n_total):
                if idx in train_zero:
                    split = "train"
                elif idx in test_zero:
                    split = "test"
                else:
                    continue

                raw_img = np.asarray(images_ds[idx], dtype=np.uint8)
                # MATLAB (480, 640, 3, 1449) -> HDF5 (1449, 3, 640, 480) -> transpose (2, 1, 0) -> (480, 640, 3)
                if raw_img.shape == (3, 640, 480):
                    rgb = np.ascontiguousarray(np.transpose(raw_img, (2, 1, 0)))
                elif raw_img.shape == (3, 480, 640):
                    rgb = np.ascontiguousarray(np.transpose(raw_img, (1, 2, 0)))
                else:
                    raise RuntimeError(f"Unexpected NYUv2 image shape at {idx}: {raw_img.shape}")

                raw_d = np.asarray(depths_ds[idx], dtype=np.float32)
                if raw_d.shape == (640, 480):
                    depth = np.ascontiguousarray(np.transpose(raw_d, (1, 0)))
                elif raw_d.shape == (480, 640):
                    depth = np.ascontiguousarray(raw_d)
                else:
                    raise RuntimeError(f"Unexpected NYUv2 depth shape at {idx}: {raw_d.shape}")

                mid_h = depth.shape[0] // 2
                top_depths.append(float(np.mean(depth[:mid_h])))
                bot_depths.append(float(np.mean(depth[mid_h:])))

                rgb_rel = f"rgb/nyu_{idx:04d}.png"
                depth_rel = f"depth/nyu_{idx:04d}.npy"
                Image.fromarray(rgb).save(bench_dir / rgb_rel)
                os.chmod(bench_dir / rgb_rel, 0o600)
                np.save(bench_dir / depth_rel, depth)
                os.chmod(bench_dir / depth_rel, 0o600)

                scene_id = (
                    _decode_h5_char_ref(hf, scene_refs[idx])
                    if (scene_refs is not None and idx < len(scene_refs))
                    else f"scene_{idx:04d}"
                )
                records.append(
                    {
                        "name": f"nyu_{idx:04d}",
                        "rgb": rgb_rel,
                        "depth": depth_rel,
                        "split": split,
                        "scene_id": scene_id,
                    }
                )

        # Geometric upright invariant: indoor floor (bottom half) is closer on average than upper walls/ceiling.
        mean_top = float(np.mean(top_depths))
        mean_bot = float(np.mean(bot_depths))
        if not (mean_bot < mean_top):
            raise RuntimeError(
                f"NYUv2 orientation check failed: bottom mean depth ({mean_bot:.3f}m) "
                f">= top mean depth ({mean_top:.3f}m)"
            )
        atomic_write_jsonl(manifest_path, records, mode=0o600)
    finally:
        splits_tmp.unlink(missing_ok=True)
        mat_tmp.unlink(missing_ok=True)

    n_tr = sum(1 for r in records if r["split"] == "train")
    n_te = sum(1 for r in records if r["split"] == "test")
    meta = _write_ready(
        bench_dir,
        {
            "benchmark": "nyuv2",
            "manifest": str(manifest_path),
            "n_train": n_tr,
            "n_test": n_te,
            "mean_top_depth_m": round(mean_top, 4),
            "mean_bottom_depth_m": round(mean_bot, 4),
        },
    )
    return {"status": "built", **meta}


def _machine_devbench_tree_valid(bench_dir: Path, expected_manifests: int = 1) -> bool:
    if not ((bench_dir / "Lexical").is_dir() and (bench_dir / "Grammatical").is_dir()):
        return False
    manifests = sorted(p for p in bench_dir.rglob("manifest_*.json") if not p.name.startswith("."))
    if len(manifests) < max(1, expected_manifests):
        return False
    try:
        first_data = json.loads(manifests[0].read_text(encoding="utf-8"))
        items = first_data.get("items", [])
        if not items:
            return False
        img_rel = items[0].get("image_positive") or items[0].get("image_0")
        return bool(img_rel) and (manifests[0].parent / str(img_rel)).is_file()
    except Exception:
        return False


def prepare_machine_devbench(
    root: Path,
    *,
    local_source: Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    bench_dir = _mkdir_private(root / "machine_devbench")
    cached = _read_ready(bench_dir)
    if (
        cached is not None
        and _machine_devbench_tree_valid(bench_dir, int(cached.get("n_manifests", 1)))
        and not force
    ):
        return {"status": "reused", **cached}

    for stale in ("Lexical", "Grammatical", "MachineDevBench"):
        stale_path = bench_dir / stale
        if stale_path.exists():
            shutil.rmtree(stale_path)

    if (
        local_source is not None
        and _machine_devbench_tree_valid(local_source, 1)
    ):
        for sub in ("Lexical", "Grammatical"):
            shutil.copytree(local_source / sub, bench_dir / sub)
        _enforce_private_tree(bench_dir)
    else:
        tar_tmp = bench_dir / "_MachineDevBench.tar"
        try:
            _download_file(MACHINE_DEVBENCH_URL, tar_tmp)
            _extract_tar_private_fresh(tar_tmp, bench_dir)
            wrapped = bench_dir / "MachineDevBench"
            if wrapped.is_dir():
                for child in list(wrapped.iterdir()):
                    target = bench_dir / child.name
                    if target.exists():
                        shutil.rmtree(target)
                    shutil.move(str(child), str(target))
                wrapped.rmdir()
        finally:
            tar_tmp.unlink(missing_ok=True)

    manifests = sorted(p for p in bench_dir.rglob("manifest_*.json") if not p.name.startswith("."))
    if not manifests or not _machine_devbench_tree_valid(bench_dir, len(manifests)):
        raise RuntimeError("No valid Machine-DevBench manifest_*.json + image files found after staging")
    meta = _write_ready(
        bench_dir,
        {"benchmark": "machine_devbench", "data_root": str(bench_dir), "n_manifests": len(manifests)},
    )
    return {"status": "built", **meta}


def _zorro_bucket(paradigm: str) -> str | None:
    matches = [task for prefix, task in ZORRO_PARADIGM_TO_TASK.items() if paradigm.startswith(prefix)]
    if not matches:
        return None
    return max(
        matches,
        key=lambda task: max(len(p) for p, t in ZORRO_PARADIGM_TO_TASK.items() if t == task),
    )


def convert_zorro_sentences_dir(sentences_dir: Path, out_dir: Path) -> dict[str, int]:
    """Convert raw Zorro ``sentences/babyberta/*.txt`` (alternating bad/good lines) to per-task JSONLs."""
    _mkdir_private(out_dir)
    by_task: dict[str, list[dict[str, str]]] = {}
    for txt in sorted(p for p in sentences_dir.glob("*.txt") if not p.name.startswith(".")):
        task = _zorro_bucket(txt.stem)
        if task is None:
            continue
        lines = [
            line.strip().replace(" .", ".").replace(" ?", "?")
            for line in txt.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for i in range(0, len(lines) - 1, 2):
            sentence_bad, sentence_good = lines[i], lines[i + 1]
            by_task.setdefault(task, []).append(
                {"sentence_good": sentence_good, "sentence_bad": sentence_bad, "phenomena": task}
            )
    counts: dict[str, int] = {}
    for task, pairs in sorted(by_task.items()):
        atomic_write_jsonl(out_dir / f"{task}.json", pairs, mode=0o600)
        counts[task] = len(pairs)
    return counts


def prepare_zorro(root: Path, *, force: bool = False) -> dict[str, Any]:
    bench_dir = _mkdir_private(root / "zorro")
    cached = _read_ready(bench_dir)
    expected_tasks = set(ZORRO_PARADIGM_TO_TASK.values())
    if (
        cached is not None
        and all((bench_dir / f"{t}.json").is_file() for t in expected_tasks)
        and not force
    ):
        return {"status": "reused", **cached}

    repo_tmp = bench_dir / "_repo"
    if repo_tmp.exists():
        shutil.rmtree(repo_tmp)
    try:
        subprocess.run(["git", "clone", "--depth=1", ZORRO_REPO_URL, str(repo_tmp)], check=True)
        sentences_dir = repo_tmp / "sentences" / "babyberta"
        if not sentences_dir.is_dir():
            raise FileNotFoundError("Zorro repo missing sentences/babyberta directory")
        counts = convert_zorro_sentences_dir(sentences_dir, bench_dir)
    finally:
        shutil.rmtree(repo_tmp, ignore_errors=True)

    if set(counts.keys()) != expected_tasks:
        raise RuntimeError(f"Expected 13 Zorro tasks, got {sorted(counts.keys())}")
    meta = _write_ready(
        bench_dir,
        {
            "benchmark": "zorro",
            "data_dir": str(bench_dir),
            "n_tasks": len(counts),
            "n_pairs_total": sum(counts.values()),
        },
    )
    return {"status": "built", **meta}


def prepare_ltswap(root: Path, *, force: bool = False) -> dict[str, Any]:
    bench_dir = _mkdir_private(root / "ltswap")
    bv_dir = bench_dir / "babyview"
    cached = _read_ready(bench_dir)
    if (
        cached is not None
        and bv_dir.is_dir()
        and all((bv_dir / fn).is_file() for fn in LTSWAP_EXPECTED_FILES)
        and not force
    ):
        return {"status": "reused", **cached}

    tar_tmp = bench_dir / "_LTSwap.tar"
    try:
        _download_file(LTSWAP_URL, tar_tmp)
        _extract_tar_private_fresh(tar_tmp, bench_dir)
        if not bv_dir.is_dir():
            subdirs = [p for p in bench_dir.iterdir() if p.is_dir() and not p.name.startswith(".")]
            if len(subdirs) == 1 and (subdirs[0] / "babyview").is_dir():
                wrapper = subdirs[0]
                for child in list(wrapper.iterdir()):
                    dst = bench_dir / child.name
                    if dst.exists():
                        shutil.rmtree(dst)
                    shutil.move(str(child), str(dst))
                wrapper.rmdir()
    finally:
        tar_tmp.unlink(missing_ok=True)

    if not (bv_dir.is_dir() and all((bv_dir / fn).is_file() for fn in LTSWAP_EXPECTED_FILES)):
        raise RuntimeError("LTSwap extraction missing expected babyview/*_pairs.txt files")
    meta = _write_ready(
        bench_dir,
        {"benchmark": "ltswap", "babyview_dir": str(bv_dir), "root_dir": str(bench_dir)},
    )
    return {"status": "built", **meta}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-root",
        type=Path,
        required=True,
        help="Owner-private directory for staged evaluation benchmarks.",
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=list(ALL_BENCHMARKS),
        choices=ALL_BENCHMARKS,
        help="Subset of benchmarks to stage (default: all 8).",
    )
    parser.add_argument(
        "--local-machine-devbench",
        type=Path,
        default=None,
        help="Optional local pre-extracted MachineDevBench directory to copy instead of downloading.",
    )
    parser.add_argument("--force", action="store_true", help="Rebuild even if .ready.json exists.")
    args = parser.parse_args(argv)

    root = _mkdir_private(Path(args.out_root))
    hf_tmp_cache = _mkdir_private(root / ".hf_download_cache")
    summary: dict[str, Any] = {}

    dispatch = {
        "tapvid_davis": lambda: prepare_tapvid_davis(root, force=args.force),
        "stereo_depth": lambda: prepare_stereo_depth(root, force=args.force, keep_hf_cache=hf_tmp_cache),
        "spelke_bench": lambda: prepare_spelke_bench(root, force=args.force),
        "intuitive_physics": lambda: prepare_intuitive_physics(root, force=args.force, keep_hf_cache=hf_tmp_cache),
        "nyuv2": lambda: prepare_nyuv2(root, force=args.force),
        "machine_devbench": lambda: prepare_machine_devbench(
            root, local_source=args.local_machine_devbench, force=args.force
        ),
        "zorro": lambda: prepare_zorro(root, force=args.force),
        "ltswap": lambda: prepare_ltswap(root, force=args.force),
    }

    for name in args.benchmarks:
        res = dispatch[name]()
        summary[name] = res
        print(json.dumps({"event": "benchmark_ready", **res}, sort_keys=True), flush=True)

    shutil.rmtree(hf_tmp_cache, ignore_errors=True)
    atomic_write_text(
        root / "benchmarks_manifest.json",
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        mode=0o600,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
