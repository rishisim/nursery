"""Train-split-only ByteLevel BPE tokenizer and Pilot Check 3 frequency buckets.

Strictly zero web data and strictly zero validation/test transcript leakage:
only recordings with ``split == "train"`` (after excluding KCHI/CHI and low-
confidence utterances) are ever passed to tokenizer training or word-frequency
bucket computation.
"""

from __future__ import annotations

import json
import math
import os
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer, decoders, models, pre_tokenizers

try:
    from tokenizers import trainers
except ImportError:  # pragma: no cover - tokenizers >= 1.0
    import tokenizers.trainers as trainers  # type: ignore[no-redef]

from nursery.data.babyview_transcripts import WORD_RE

SPECIAL_TOKENS: tuple[str, ...] = ("<pad>", "<bos>", "<eos>", "<unk>")
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3
DEFAULT_VOCAB_SIZE = 8192

FREQ_BUCKET_FREQUENT = 0
FREQ_BUCKET_MEDIUM = 1
FREQ_BUCKET_RARE = 2
FREQ_BUCKET_UNKNOWN = -1


def filter_caregiver_utterances(
    utterances: list[dict[str, Any]],
    *,
    exclude_speakers: frozenset[str] = frozenset({"KCHI", "CHI"}),
    min_confidence: float | None = 0.5,
) -> list[dict[str, Any]]:
    """Keep finite-onset caregiver utterances meeting speaker and confidence gates."""
    kept: list[dict[str, Any]] = []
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
        text = str(utt.get("text") or "").strip()
        if not text:
            continue
        onset = utt.get("onset_sec")
        if onset is None:
            continue
        try:
            onset_f = float(onset)
        except (TypeError, ValueError):
            continue
        if math.isnan(onset_f):
            continue
        kept.append({**utt, "onset_sec": onset_f, "text": text})
    kept.sort(key=lambda u: u["onset_sec"])
    return kept


def train_byte_level_bpe(
    train_texts: Iterable[str],
    out_tokenizer_json: Path,
    *,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    min_frequency: int = 2,
) -> Tokenizer:
    """Train a from-scratch ByteLevel BPE tokenizer on train-split texts only."""
    cleaned = [t.strip() for t in train_texts if t and t.strip()]
    if not cleaned:
        raise ValueError("Cannot train tokenizer on an empty train corpus")

    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=list(SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(cleaned, trainer=trainer)

    out_tokenizer_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_tokenizer_json.with_suffix(out_tokenizer_json.suffix + ".partial")
    tok.save(str(tmp))
    os.replace(tmp, out_tokenizer_json)
    return tok


def load_bpe_tokenizer(tokenizer_json: Path) -> Tokenizer:
    """Load a saved ByteLevel BPE tokenizer from disk."""
    return Tokenizer.from_file(str(tokenizer_json))


def encode_utterance(
    tokenizer: Tokenizer,
    text: str,
    *,
    max_tokens: int = 32,
) -> tuple[list[int], int]:
    """Encode an utterance as ``[<bos>, ..., <eos>]`` padded to ``max_tokens``."""
    if max_tokens < 2:
        raise ValueError("max_tokens must be at least 2 for <bos> and <eos>")
    ids = tokenizer.encode(text.strip()).ids
    body = ids[: max_tokens - 2]
    seq = [BOS_ID, *body, EOS_ID]
    valid_len = len(seq)
    if valid_len < max_tokens:
        seq.extend([PAD_ID] * (max_tokens - valid_len))
    return seq, valid_len


def build_word_frequency_buckets(
    train_texts: Iterable[str],
    *,
    top_frequent_k: int = 20,
    medium_quantile: float = 0.75,
) -> dict[str, Any]:
    """Build train-split-only word frequency buckets for Pilot Check 3.

    Words are split into three mutually exclusive buckets by train-split count:
    - ``0`` (frequent): top ``top_frequent_k`` most frequent word types
    - ``1`` (medium): remaining words with count >= median/quantile threshold
    - ``2`` (rare): long-tail words below the medium threshold
    """
    counts: Counter[str] = Counter()
    for text in train_texts:
        counts.update(WORD_RE.findall((text or "").lower()))

    if not counts:
        return {
            "top_frequent_k": top_frequent_k,
            "medium_min_count": 1,
            "frequent_words": [],
            "medium_words": [],
            "rare_word_count": 0,
            "total_word_types": 0,
            "total_word_tokens": 0,
        }

    ranked = counts.most_common()
    frequent = [w for w, _ in ranked[:top_frequent_k]]
    rest = ranked[top_frequent_k:]

    if rest:
        rest_counts = sorted(c for _, c in rest)
        q_idx = min(len(rest_counts) - 1, max(0, round(medium_quantile * (len(rest_counts) - 1))))
        medium_min = max(2, rest_counts[q_idx])
    else:
        medium_min = 2

    medium = [w for w, c in rest if c >= medium_min]
    rare_count = sum(1 for _, c in rest if c < medium_min)

    return {
        "top_frequent_k": top_frequent_k,
        "medium_min_count": int(medium_min),
        "frequent_words": frequent,
        "medium_words": medium,
        "rare_word_count": int(rare_count),
        "total_word_types": len(counts),
        "total_word_tokens": int(sum(counts.values())),
    }


def classify_utterance_frequency_bucket(
    text: str,
    frequent_words: set[str] | frozenset[str],
    medium_words: set[str] | frozenset[str],
) -> int:
    """Assign an utterance to its rarest word bucket (2=rare > 1=medium > 0=frequent).

    Using the rarest content word present prevents common carrier frames like
    "look at the <rare_toy>" from masking rare-word survival in Pilot Check 3.
    """
    words = WORD_RE.findall((text or "").lower())
    if not words:
        return FREQ_BUCKET_UNKNOWN
    if any(w not in frequent_words and w not in medium_words for w in words):
        return FREQ_BUCKET_RARE
    if any(w in medium_words for w in words):
        return FREQ_BUCKET_MEDIUM
    return FREQ_BUCKET_FREQUENT


def save_frequency_buckets(path: Path, buckets: dict[str, Any]) -> Path:
    """Atomically write Pilot Check 3 frequency buckets JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(buckets, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path
