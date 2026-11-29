"""Byte-level Byte-Pair-Encoding (BPE) tokenizer, written from scratch.

How it works
------------
1. Text is first converted to UTF-8 bytes, so the base vocabulary is the 256
   possible byte values. Any string (any language, emoji, binary junk) can be
   represented, and decoding is exactly lossless.
2. Before learning merges, the text is split into "chunks" with a regex
   (words, numbers, punctuation runs, whitespace). Merges never cross a chunk
   boundary, so a token cannot glue the end of one word to the start of the
   next. This is the same idea as the GPT-2 pre-tokenizer, but with an
   ASCII-only pattern because Python's built-in ``re`` has no ``\\p{L}``.
   Non-ASCII characters fall into the "other symbols" group; they are still
   encoded losslessly as bytes.
3. Training repeatedly finds the most frequent adjacent pair of token ids
   (counted over all chunks, weighted by how often each chunk occurs) and
   replaces it with a new id. Each merge adds one token to the vocabulary.
4. Encoding a new string applies the learned merges in the order they were
   learned (lowest "rank" first), which reproduces the training segmentation.

Reference: Sennrich, Haddow & Birch (2016), "Neural Machine Translation of
Rare Words with Subword Units" (BPE for NLP); Radford et al. (2019), GPT-2
(byte-level BPE).
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

# ASCII approximation of the GPT-2 pre-tokenization pattern. The alternatives
# cover every possible character (the last two groups catch all whitespace and
# everything that is not whitespace/letter/digit), so concatenating the
# matches always reproduces the input exactly. tests/test_tokenizer.py checks
# this property.
SPLIT_PATTERN = re.compile(
    r"'s|'t|'re|'ve|'m|'ll|'d"  # common English contractions
    r"| ?[A-Za-z]+"  # a word, optionally with its leading space
    r"| ?[0-9]+"  # a number, optionally with its leading space
    r"| ?[^\sA-Za-z0-9]+"  # punctuation / other symbols / non-ASCII bytes
    r"|\s+(?!\S)"  # whitespace run not followed by a non-space char
    r"|\s+"  # any remaining whitespace
)

Pair = tuple[int, int]


def split_text(text: str) -> list[str]:
    """Split text into pre-tokenization chunks. ``"".join(result) == text``."""
    return SPLIT_PATTERN.findall(text)


def _merge_ids(ids: list[int], pair: Pair, new_id: int) -> list[int]:
    """Return a copy of ``ids`` with every non-overlapping ``pair`` replaced by ``new_id``.

    Scans left to right, so ``aaa`` with pair ``(a, a)`` becomes ``[X, a]``.
    """
    out: list[int] = []
    i = 0
    n = len(ids)
    while i < n:
        if i < n - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def _pair_counts(ids: list[int]) -> Counter[Pair]:
    """Count adjacent pairs in one id sequence (overlaps counted, like ``zip``)."""
    return Counter(zip(ids, ids[1:]))


class BPETokenizer:
    """Byte-level BPE tokenizer.

    Attributes:
        merges: Ordered mapping ``(left_id, right_id) -> new_id``. Insertion
            order equals merge rank (earlier = higher priority).
        vocab: ``id -> bytes`` for every token id (including special tokens).
        special_tokens: ``string -> id`` for tokens such as ``<|endoftext|>``
            that are never split and never produced by merges.
    """

    def __init__(self) -> None:
        self.merges: dict[Pair, int] = {}
        self.special_tokens: dict[str, int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self._cache: dict[str, list[int]] = {}

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #
    def train(
        self,
        text: str,
        vocab_size: int,
        special_tokens: list[str] | None = None,
        verbose: bool = False,
    ) -> None:
        """Learn ``vocab_size - 256 - len(special_tokens)`` merges from ``text``.

        Implementation note: a naive trainer recounts every pair in the corpus
        after each merge. Here we count each *unique chunk* once (weighted by
        its frequency) and, after a merge, only update the chunks that actually
        contained the merged pair, using an inverted index ``pair -> chunk ids``.
        This makes training on TinyShakespeare take seconds instead of minutes.
        """
        special_tokens = special_tokens or []
        num_merges = vocab_size - 256 - len(special_tokens)
        if num_merges < 0:
            raise ValueError("vocab_size must be >= 256 + number of special tokens")

        # Special tokens are removed from the training text so merges never
        # learn pieces of them.
        if special_tokens:
            pattern = "|".join(re.escape(s) for s in special_tokens)
            text = re.sub(pattern, " ", text)

        chunk_freq = Counter(split_text(text))
        words: list[list[int]] = [list(c.encode("utf-8")) for c in chunk_freq]
        freqs: list[int] = list(chunk_freq.values())

        # Global pair statistics and inverted index.
        pair_counts: Counter[Pair] = Counter()
        where: dict[Pair, set[int]] = defaultdict(set)
        for w_idx, ids in enumerate(words):
            for p in zip(ids, ids[1:]):
                pair_counts[p] += freqs[w_idx]
                where[p].add(w_idx)

        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}
        for k in range(num_merges):
            if not pair_counts:
                break  # every chunk is a single token; nothing left to merge
            # Most frequent pair; ties broken by the smallest pair so that
            # training is deterministic regardless of dict ordering.
            best = min(pair_counts, key=lambda p: (-pair_counts[p], p))
            if pair_counts[best] <= 0:
                break
            new_id = 256 + k
            self.merges[best] = new_id
            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]

            # Update only the chunks that contain `best`.
            for w_idx in list(where[best]):
                old = words[w_idx]
                new = _merge_ids(old, best, new_id)
                f = freqs[w_idx]
                for p, c in _pair_counts(old).items():
                    pair_counts[p] -= c * f
                    if pair_counts[p] <= 0:
                        del pair_counts[p]
                    where[p].discard(w_idx)
                for p, c in _pair_counts(new).items():
                    pair_counts[p] += c * f
                    where[p].add(w_idx)
                words[w_idx] = new
            where.pop(best, None)
            if verbose and (k + 1) % 200 == 0:
                print(f"merge {k + 1}/{num_merges}: {self.vocab[new_id]!r}")

        # Special tokens go after all merge-learned ids.
        next_id = 256 + len(self.merges)
        self.special_tokens = {}
        for i, s in enumerate(special_tokens):
            self.special_tokens[s] = next_id + i
            self.vocab[next_id + i] = s.encode("utf-8")
        self._cache = {}

    # ------------------------------------------------------------------ #
    # Encoding / decoding
    # ------------------------------------------------------------------ #
    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def _encode_chunk(self, chunk: str) -> list[int]:
        """Encode a single pre-tokenized chunk by applying merges in rank order."""
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            # Among adjacent pairs, pick the one learned earliest. Merging it
            # first reproduces the order the trainer applied merges in.
            pairs = set(zip(ids, ids[1:]))
            best = min(pairs, key=lambda p: self.merges.get(p, float("inf")))
            if best not in self.merges:
                break
            ids = _merge_ids(ids, best, self.merges[best])
        self._cache[chunk] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        """Encode a string to token ids. Special tokens are matched verbatim."""
        if self.special_tokens:
            pattern = "(" + "|".join(re.escape(s) for s in self.special_tokens) + ")"
            parts = re.split(pattern, text)
        else:
            parts = [text]
        out: list[int] = []
        for part in parts:
            if part in self.special_tokens:
                out.append(self.special_tokens[part])
                continue
            for chunk in split_text(part):
                out.extend(self._encode_chunk(chunk))
        return out

    def decode(self, ids: list[int]) -> str:
        """Decode ids back to a string.

        Bytes are joined first and decoded once, so multi-byte UTF-8
        characters split across tokens are reassembled correctly. Invalid
        byte sequences (possible when *sampling* from a model) are replaced
        with U+FFFD instead of raising.
        """
        data = b"".join(self.vocab[i] for i in ids)
        return data.decode("utf-8", errors="replace")

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, path: str | Path) -> None:
        """Save merges and special tokens as JSON (vocab is rebuilt on load)."""
        obj = {
            "merges": [[a, b, new] for (a, b), new in self.merges.items()],
            "special_tokens": self.special_tokens,
        }
        Path(path).write_text(json.dumps(obj), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
        tok = cls()
        for a, b, new in obj["merges"]:
            tok.merges[(a, b)] = new
            tok.vocab[new] = tok.vocab[a] + tok.vocab[b]
        for s, i in obj["special_tokens"].items():
            tok.special_tokens[s] = i
            tok.vocab[i] = s.encode("utf-8")
        return tok
