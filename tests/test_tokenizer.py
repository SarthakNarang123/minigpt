"""Tests for the byte-level BPE tokenizer."""

from collections import Counter

import pytest

from minigpt.tokenizer import BPETokenizer, _merge_ids, split_text

CORPUS = (
    "First Citizen:\nBefore we proceed any further, hear me speak.\n\n"
    "All:\nSpeak, speak.\n\nFirst Citizen:\nYou are all resolved rather to die "
    "than to famish?\n\nAll:\nResolved. resolved.\n"
) * 20


def naive_train(text: str, num_merges: int) -> dict[tuple[int, int], int]:
    """Slow reference trainer: recount every pair from scratch after each merge."""
    words = [list(c.encode("utf-8")) for c in split_text(text)]
    merges = {}
    for k in range(num_merges):
        counts: Counter = Counter()
        for w in words:
            counts.update(zip(w, w[1:]))
        if not counts:
            break
        best = min(counts, key=lambda p: (-counts[p], p))
        merges[best] = 256 + k
        words = [_merge_ids(w, best, 256 + k) for w in words]
    return merges


@pytest.mark.parametrize(
    "text",
    ["", "hello world", "  leading and trailing  ", "tabs\tand\nnewlines\r\n",
     "naïve café — 日本語 🙂", "it's they'll we'd", "x=3.14; y=[1,2,3]!!!"],
)
def test_split_is_lossless(text):
    assert "".join(split_text(text)) == text


def test_merge_ids_non_overlapping():
    assert _merge_ids([1, 1, 1], (1, 1), 9) == [9, 1]
    assert _merge_ids([1, 2, 3, 1, 2], (1, 2), 9) == [9, 3, 9]


def test_incremental_training_matches_naive_reference():
    tok = BPETokenizer()
    tok.train(CORPUS, vocab_size=256 + 60)
    assert tok.merges == naive_train(CORPUS, 60)


@pytest.fixture(scope="module")
def tok():
    t = BPETokenizer()
    t.train(CORPUS, vocab_size=256 + 80, special_tokens=["<|endoftext|>"])
    return t


@pytest.mark.parametrize(
    "text",
    ["First Citizen: speak!", "unseen words zxqv", "naïve café — 日本語 🙂",
     "", "\n\n\n", "a<|endoftext|>b"],
)
def test_round_trip(tok, text):
    assert tok.decode(tok.encode(text)) == text


def test_compresses_training_text(tok):
    ids = tok.encode(CORPUS)
    assert len(ids) < 0.5 * len(CORPUS.encode("utf-8"))


def test_encoding_matches_training_segmentation(tok):
    """Encoding a training chunk must reproduce the trainer's final segmentation."""
    words = [list(c.encode("utf-8")) for c in split_text(CORPUS)]
    for pair, new_id in tok.merges.items():
        words = [_merge_ids(w, pair, new_id) for w in words]
    expected = [i for w in words for i in w]
    assert tok.encode(CORPUS) == expected


def test_special_token(tok):
    eot = tok.special_tokens["<|endoftext|>"]
    ids = tok.encode("hi<|endoftext|>there")
    assert ids.count(eot) == 1
    # The tiny corpus runs out of pairs before 79 merges, so the vocab can be
    # smaller than requested; the special token always takes the last id.
    assert tok.vocab_size <= 256 + 80
    assert eot == tok.vocab_size - 1


def test_save_load(tok, tmp_path):
    p = tmp_path / "tok.json"
    tok.save(p)
    tok2 = BPETokenizer.load(p)
    s = "Resolved, resolved! <|endoftext|> café"
    assert tok2.encode(s) == tok.encode(s)
    assert tok2.vocab == tok.vocab


def test_decode_invalid_bytes_does_not_raise(tok):
    # A lone UTF-8 continuation byte is invalid; decoding must not crash.
    assert "�" in tok.decode([0x80])
