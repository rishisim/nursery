"""BabyView transcript loading, utterance grouping, and concrete-noun classification."""

from __future__ import annotations

from collections import Counter
import csv
from pathlib import Path
import re
from typing import Any

import numpy as np

# Transparent early-vocabulary concrete object noun list (MacArthur-Bates CDI /
# Wordbank core concrete objects, body parts, foods, animals, and household items).
CONCRETE_OBJECT_NOUNS: frozenset[str] = frozenset(
    {
        "apple", "apples", "arm", "arms", "baby", "bag", "ball", "balls", "balloon",
        "banana", "bananas", "bath", "bear", "bed", "bell", "belly", "berry", "berries",
        "bib", "bike", "bird", "birds", "blanket", "block", "blocks", "boat", "book",
        "books", "boot", "boots", "bottle", "bottles", "bowl", "box", "bread", "broom",
        "brush", "bubble", "bubbles", "bucket", "bug", "bunny", "bus", "butter",
        "button", "cake", "camera", "can", "candle", "candy", "car", "cars", "carrot",
        "cat", "cats", "cereal", "chair", "cheese", "chicken", "clock", "coat", "coffee",
        "comb", "cookie", "cookies", "couch", "cow", "cracker", "crackers", "crayon",
        "crib", "cup", "cups", "diaper", "dish", "dog", "doggy", "dogs", "doll", "door",
        "drawer", "dress", "drum", "duck", "ear", "ears", "egg", "eggs", "elephant",
        "eye", "eyes", "face", "fan", "finger", "fingers", "fish", "floor", "flower",
        "flowers", "food", "foot", "feet", "fork", "frog", "fruit", "giraffe", "glass",
        "glasses", "glove", "grape", "grapes", "grass", "hair", "hammer", "hand", "hands",
        "hat", "head", "horse", "house", "ice", "jacket", "jar", "juice", "key", "keys",
        "kitchen", "kitty", "knee", "knife", "lamp", "leaf", "leaves", "leg", "legs",
        "light", "lion", "lip", "lips", "mat", "meat", "milk", "mirror", "mitten",
        "monkey", "moon", "mouse", "mouth", "mug", "napkin", "neck", "noodle", "noodles",
        "nose", "orange", "owl", "pajamas", "pan", "pants", "paper", "pasta", "pea",
        "peas", "peach", "pear", "pen", "pencil", "penny", "phone", "piano", "picture",
        "pie", "pig", "pillow", "pizza", "plane", "plant", "plate", "pocket", "pot",
        "potato", "puddle", "puppy", "puzzle", "rabbit", "radio", "rain", "rattle",
        "rice", "ring", "rock", "rug", "sandwich", "scarf", "scissors", "seat", "sheep",
        "shirt", "shoe", "shoes", "shovel", "sink", "slide", "snack", "snow", "soap",
        "sock", "socks", "sofa", "soup", "spoon", "squirrel", "stairs", "star", "stick",
        "sticker", "stomach", "stove", "strawberry", "stroller", "sun", "sweater",
        "swing", "table", "tape", "tea", "teddy", "teeth", "tiger", "tissue", "toast",
        "toe", "toes", "toilet", "tomato", "tongue", "tooth", "toothbrush", "towel",
        "toy", "toys", "train", "trash", "tree", "trees", "truck", "trucks", "tub",
        "tummy", "turtle", "tv", "umbrella", "van", "wagon", "wall", "watch", "water",
        "wheel", "wheels", "window", "yogurt", "zebra", "zipper",
    }
)

WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")
REC_ID_RE = re.compile(r"rec[A-Za-z0-9]{10,}")


def is_naming_utterance(text: str, noun_lexicon: frozenset[str] = CONCRETE_OBJECT_NOUNS) -> bool:
    """Return True if an utterance mentions at least one concrete object noun."""
    tokens = WORD_RE.findall((text or "").lower())
    return any(tok in noun_lexicon for tok in tokens)


def classify_utterances(
    utterances: list[dict[str, Any]],
    *,
    exclude_speakers: frozenset[str] = frozenset({"KCHI", "CHI"}),
    min_confidence: float | None = 0.5,
    noun_lexicon: frozenset[str] = CONCRETE_OBJECT_NOUNS,
) -> tuple[np.ndarray, np.ndarray]:
    """Split caregiver utterance onset timestamps (sec) into naming vs. non-naming."""
    naming: list[float] = []
    non_naming: list[float] = []
    for utt in utterances:
        spk = str(utt.get("speaker") or "").strip().upper()
        if spk and spk in exclude_speakers:
            continue
        conf = utt.get("mean_confidence")
        if min_confidence is not None and conf is not None:
            try:
                if float(conf) < min_confidence:
                    continue
            except (TypeError, ValueError):
                pass
        t = utt.get("onset_sec")
        if t is None:
            continue
        try:
            t_val = float(t)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(t_val):
            continue
        if is_naming_utterance(str(utt.get("text") or ""), noun_lexicon=noun_lexicon):
            naming.append(t_val)
        else:
            non_naming.append(t_val)
    return np.asarray(naming, dtype=np.float64), np.asarray(non_naming, dtype=np.float64)


def _parse_optional_float(raw: str | None) -> float | None:
    if raw is None or not str(raw).strip():
        return None
    try:
        val = float(raw)
        return val if np.isfinite(val) else None
    except (TypeError, ValueError):
        return None


def load_transcripts_by_video(
    transcript_csv: Path,
    *,
    allowed_video_ids: set[str] | None = None,
    return_quality_stats: bool = False,
) -> dict[str, list[dict[str, Any]]] | tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Load BabyView transcript CSV grouped by unique_video_id (private scratch only).

    Automatically detects token-level BabyView CSVs (one row per word with repeated
    `utterance` / `utterance_id`) and collapses them into one entry per utterance so
    an N-word sentence is never counted N times. When `allowed_video_ids` is provided,
    rows for other videos are skipped on the fly to keep memory usage low on 4.5M-row CSVs.
    """
    grouped: dict[str, list[dict[str, Any]]] = {}
    speaker_counts: Counter[str] = Counter()
    conf_sum_by_speaker: dict[str, float] = {}
    conf_cnt_by_speaker: Counter[str] = Counter()
    low_conf_utterances = 0
    total_raw_rows = 0

    with transcript_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        cols = list(reader.fieldnames or [])
        lower = {c.lower(): c for c in cols}
        vid_col = next(
            (lower[k] for k in ("unique_video_id", "video_id", "superseded_gcp_name_feb25", "file_name") if k in lower),
            None,
        )
        onset_col = next(
            (
                lower[k]
                for k in (
                    "utterance_start",
                    "token_start_time",
                    "start_time",
                    "onset",
                    "start",
                    "start_sec",
                    "timestamp_start",
                )
                if k in lower
            ),
            None,
        )
        end_col = next(
            (
                lower[k]
                for k in (
                    "utterance_end",
                    "token_end_time",
                    "end_time",
                    "offset",
                    "end",
                    "end_sec",
                    "timestamp_end",
                )
                if k in lower
            ),
            None,
        )
        text_col = next(
            (lower[k] for k in ("utterance", "text", "transcript", "utterance_text") if k in lower),
            None,
        )
        token_col = next((lower[k] for k in ("token", "word") if k in lower), None)
        utt_id_col = next((lower[k] for k in ("utterance_id", "segment_id", "utt_id", "utterance_num") if k in lower), None)
        spk_col = next((lower[k] for k in ("speaker", "speaker_id", "vtc_speaker", "tier") if k in lower), None)
        conf_col = next((lower[k] for k in ("confidence", "score", "word_confidence", "avg_confidence") if k in lower), None)

        if not (vid_col and onset_col and (text_col or token_col)):
            raise KeyError(f"Unrecognized transcript CSV schema: {cols}")

        is_token_level = token_col is not None
        active: dict[str, dict[str, Any]] = {}

        def _flush_utt(uvid_key: str) -> None:
            nonlocal low_conf_utterances
            cur = active.pop(uvid_key, None)
            if cur is None:
                return
            confs = cur["confs"]
            mean_conf = float(np.mean(confs)) if confs else None
            spk_label = cur["speaker"] or "UNKNOWN"
            speaker_counts[spk_label] += 1
            if mean_conf is not None:
                conf_sum_by_speaker[spk_label] = conf_sum_by_speaker.get(spk_label, 0.0) + mean_conf
                conf_cnt_by_speaker[spk_label] += 1
                if mean_conf < 0.5:
                    low_conf_utterances += 1
            text_final = cur["utterance_text"] or " ".join(cur["tokens"])
            grouped.setdefault(uvid_key, []).append(
                {
                    "onset_sec": cur["onset_sec"],
                    "offset_sec": cur["offset_sec"],
                    "text": text_final,
                    "speaker": cur["speaker"],
                    "mean_confidence": mean_conf,
                }
            )

        for row in reader:
            raw_vid = (row.get(vid_col) or "").strip()
            match = REC_ID_RE.search(raw_vid)
            uvid = match.group(0) if match else raw_vid
            if not uvid:
                continue
            if allowed_video_ids is not None and uvid not in allowed_video_ids:
                continue
            total_raw_rows += 1
            onset = _parse_optional_float(row.get(onset_col))
            if onset is None:
                continue
            offset = _parse_optional_float(row.get(end_col)) if end_col else None
            conf = _parse_optional_float(row.get(conf_col)) if conf_col else None
            spk = (row.get(spk_col) or "").strip() if spk_col else ""
            utt_text = (row.get(text_col) or "").strip() if text_col else ""
            tok_text = (row.get(token_col) or "").strip() if token_col else ""
            utt_id = (row.get(utt_id_col) or "").strip() if utt_id_col else None

            if not is_token_level:
                spk_label = spk or "UNKNOWN"
                speaker_counts[spk_label] += 1
                if conf is not None:
                    conf_sum_by_speaker[spk_label] = conf_sum_by_speaker.get(spk_label, 0.0) + conf
                    conf_cnt_by_speaker[spk_label] += 1
                    if conf < 0.5:
                        low_conf_utterances += 1
                grouped.setdefault(uvid, []).append(
                    {
                        "onset_sec": onset,
                        "offset_sec": offset,
                        "text": utt_text,
                        "speaker": spk,
                        "mean_confidence": conf,
                    }
                )
                continue

            cur = active.get(uvid)
            same_utt = False
            if cur is not None:
                if utt_id is not None and cur["utt_id"] is not None:
                    same_utt = utt_id == cur["utt_id"]
                elif utt_text and cur["utterance_text"]:
                    prev_t = cur["offset_sec"] if cur["offset_sec"] is not None else cur["last_onset_sec"]
                    gap = onset - prev_t
                    same_utt = (
                        utt_text == cur["utterance_text"]
                        and spk == cur["speaker"]
                        and -0.25 <= gap <= 2.5
                    )
                else:
                    prev_t = cur["offset_sec"] if cur["offset_sec"] is not None else cur["last_onset_sec"]
                    gap = onset - prev_t
                    same_utt = (spk == cur["speaker"]) and (-0.25 <= gap <= 0.75)

            if same_utt and cur is not None:
                cur["onset_sec"] = min(cur["onset_sec"], onset)
                cur["last_onset_sec"] = max(cur["last_onset_sec"], onset)
                if offset is not None:
                    cur["offset_sec"] = max(cur["offset_sec"], offset) if cur["offset_sec"] is not None else offset
                if tok_text:
                    cur["tokens"].append(tok_text)
                if conf is not None:
                    cur["confs"].append(conf)
            else:
                if cur is not None:
                    _flush_utt(uvid)
                active[uvid] = {
                    "utt_id": utt_id,
                    "utterance_text": utt_text,
                    "speaker": spk,
                    "onset_sec": onset,
                    "last_onset_sec": onset,
                    "offset_sec": offset,
                    "tokens": [tok_text] if tok_text else [],
                    "confs": [conf] if conf is not None else [],
                }

        for uvid_key in list(active.keys()):
            _flush_utt(uvid_key)

    total_utts = sum(speaker_counts.values())
    total_conf_utts = sum(conf_cnt_by_speaker.values())
    quality_stats = {
        "detected_schema": "token_level_grouped" if is_token_level else "utterance_level",
        "total_raw_rows": total_raw_rows,
        "total_grouped_utterances": total_utts,
        "videos_with_transcripts": len(grouped),
        "speaker_utterance_counts": dict(sorted(speaker_counts.items())),
        "kchi_utterance_share": round(
            (speaker_counts.get("KCHI", 0) + speaker_counts.get("CHI", 0)) / total_utts, 4
        )
        if total_utts
        else 0.0,
        "low_confidence_below_0_5_share": round(low_conf_utterances / total_conf_utts, 4)
        if total_conf_utts
        else None,
        "mean_confidence_by_speaker": {
            spk: round(conf_sum_by_speaker[spk] / cnt, 4)
            for spk, cnt in sorted(conf_cnt_by_speaker.items())
            if cnt > 0
        },
    }
    if return_quality_stats:
        return grouped, quality_stats
    return grouped
