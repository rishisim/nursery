"""Unit tests for train-split-only ByteLevel BPE tokenizer & Pilot Check 3 buckets."""

from __future__ import annotations

from pathlib import Path

import pytest

from nursery.data.tokenizer import (
    BOS_ID,
    EOS_ID,
    FREQ_BUCKET_FREQUENT,
    FREQ_BUCKET_MEDIUM,
    FREQ_BUCKET_RARE,
    FREQ_BUCKET_UNKNOWN,
    PAD_ID,
    build_word_frequency_buckets,
    classify_utterance_frequency_bucket,
    encode_utterance,
    filter_caregiver_utterances,
    load_bpe_tokenizer,
    train_byte_level_bpe,
)


def test_filter_caregiver_utterances_excludes_children_and_low_conf():
    raw = [
        {"onset_sec": 12.0, "text": "look at the ball", "speaker": "FEM", "mean_confidence": 0.9},
        {"onset_sec": 5.0, "text": "mama", "speaker": "KCHI", "mean_confidence": 0.95},
        {"onset_sec": 6.0, "text": "dada", "speaker": "CHI", "mean_confidence": 0.95},
        {"onset_sec": 7.0, "text": "unclear mumble", "speaker": "MAL", "mean_confidence": 0.2},
        {"onset_sec": float("nan"), "text": "bad time", "speaker": "FEM", "mean_confidence": 0.9},
        {"onset_sec": 2.0, "text": "   ", "speaker": "FEM", "mean_confidence": 0.9},
        {"onset_sec": 3.0, "text": "hi baby", "speaker": "MAL", "mean_confidence": 0.8},
    ]
    kept = filter_caregiver_utterances(raw, min_confidence=0.5)
    assert [u["text"] for u in kept] == ["hi baby", "look at the ball"]


def test_train_bpe_tokenizer_roundtrip_and_padding(tmp_path: Path):
    corpus = [
        "look at the blue ball on the floor",
        "here is your yellow cup baby",
        "can you pick up the red block",
        "good job rolling the ball",
    ] * 10
    tok_path = tmp_path / "bpe.json"
    tok = train_byte_level_bpe(corpus, tok_path, vocab_size=320, min_frequency=2)
    assert tok_path.is_file()
    reloaded = load_bpe_tokenizer(tok_path)
    assert reloaded.get_vocab_size() == tok.get_vocab_size()
    assert reloaded.token_to_id("<pad>") == PAD_ID
    assert reloaded.token_to_id("<bos>") == BOS_ID
    assert reloaded.token_to_id("<eos>") == EOS_ID

    ids, valid_len = encode_utterance(reloaded, "roll the blue ball", max_tokens=16)
    assert len(ids) == 16
    assert ids[0] == BOS_ID
    assert ids[valid_len - 1] == EOS_ID
    assert all(t == PAD_ID for t in ids[valid_len:])
    decoded = reloaded.decode(ids[1 : valid_len - 1])
    assert "ball" in decoded

    with pytest.raises(ValueError, match="empty"):
        train_byte_level_bpe(["", "   "], tmp_path / "empty.json")


def test_pilot3_word_frequency_buckets_rarest_word_rule():
    train_texts = (
        ["the ball is here"] * 30
        + ["the cup is blue"] * 10
        + ["look at the xylophone"] * 1
    )
    buckets = build_word_frequency_buckets(train_texts, top_frequent_k=3, medium_quantile=0.5)
    freq = set(buckets["frequent_words"])
    med = set(buckets["medium_words"])
    assert len(freq) == 3
    assert "xylophone" not in freq and "xylophone" not in med

    # Carrier frame with rare word must classify as RARE (not masked by "the").
    assert classify_utterance_frequency_bucket("the xylophone", freq, med) == FREQ_BUCKET_RARE
    assert classify_utterance_frequency_bucket("the ball", freq, med) in (FREQ_BUCKET_FREQUENT, FREQ_BUCKET_MEDIUM)
    assert classify_utterance_frequency_bucket("123 !!!", freq, med) == FREQ_BUCKET_UNKNOWN
