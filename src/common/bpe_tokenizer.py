"""The 25,000-token byte-level BPE tokenizer trained in Phase 1.

Every phase that reuses the Phase 1 language model has to cut text into the
exact tokens the model saw in pre-training, so the phases share this file.

How a word becomes tokens:
  1. Split the text on whitespace.
  2. Write each word as its UTF-8 bytes (token ids 4-259), then add the
     end-of-word token <wb>, so decoding can put the spaces back.
  3. Repeatedly join the adjacent pair whose merge rule was learned earliest
     (the lowest new id), until no learned rule applies.
Court judgments reuse the same words constantly, so each word's tokens are
cached after the first time.

Vocabulary file (checkpoints/bpe_en_25k.json):
  "itos":   the 25,000 token strings, in id order
  "merges": the learned merge rules as [left, right] token strings;
            rule i creates token id 261 + i
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import List, Sequence, Tuple, Union

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VOCAB_PATH = REPO_ROOT / "checkpoints" / "bpe_en_25k.json"

VOCAB_SIZE = 25000
FIRST_BYTE_ID = 4      # ids 4..259 are the 256 raw bytes
FIRST_MERGE_ID = 261   # merge rule i creates id 261 + i


class ByteLevelBPE25k:
    """Encode text to Phase 1 token ids and decode ids back to text."""

    def __init__(self, itos: Sequence[str], merges: Sequence[Sequence[str]]):
        self.itos = list(itos)
        self.stoi = {token: i for i, token in enumerate(self.itos)}
        self.merges = [tuple(rule) for rule in merges]
        # (left id, right id) -> id of the merged token
        self.merge_to_id = {
            (self.stoi[left], self.stoi[right]): FIRST_MERGE_ID + i
            for i, (left, right) in enumerate(self.merges)
        }
        self.vocab_size = len(self.itos)
        self.pad_token_id = self.stoi["<pad>"]
        self.bos_token_id = self.stoi["<s>"]
        self.eos_token_id = self.stoi["</s>"]
        self.unk_token_id = self.stoi["<unk>"]
        self.word_boundary_id = self.stoi["<wb>"]
        # Per-instance caches (a decorator on the method would share one cache
        # across every tokenizer object).
        self._encode_word = lru_cache(maxsize=200_000)(self._encode_word_uncached)
        self._token_bytes = lru_cache(maxsize=None)(self._token_bytes_uncached)

    # ------------------------------------------------------------------ encode
    def _encode_word_uncached(self, word: str) -> Tuple[int, ...]:
        seq = [FIRST_BYTE_ID + b for b in word.encode("utf-8")] + [self.word_boundary_id]
        merge_to_id = self.merge_to_id
        while len(seq) > 1:
            # Find the leftmost pair whose rule was learned first (smallest id).
            best_pos, best_id = -1, None
            for i in range(len(seq) - 1):
                new_id = merge_to_id.get((seq[i], seq[i + 1]))
                if new_id is not None and (best_id is None or new_id < best_id):
                    best_pos, best_id = i, new_id
            if best_id is None:
                break
            seq[best_pos:best_pos + 2] = [best_id]
        # A tuple, so callers can't change the cached value.
        return tuple(seq)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        """Text -> token ids: split on whitespace, BPE-merge each word's bytes (ending in the word-boundary token), optionally add <s> and </s>."""
        ids = [self.bos_token_id] if add_bos else []
        encode_word = self._encode_word
        for word in text.split():
            ids.extend(encode_word(word))
        if add_eos:
            ids.append(self.eos_token_id)
        return ids

    # ------------------------------------------------------------------ decode
    def _token_bytes_uncached(self, token_id: int) -> bytes:
        token = self.itos[token_id]
        if token.startswith("<0x") and token.endswith(">"):
            return bytes([int(token[3:-1], 16)])
        if token == "<wb>":
            return b" "
        if token.startswith("<bpe_"):
            j = token_id - FIRST_MERGE_ID
            if 0 <= j < len(self.merges):
                left, right = self.merges[j]
                return self._token_bytes(self.stoi[left]) + self._token_bytes(self.stoi[right])
        return b""  # <pad>, <unk>, <s>, </s> and anything unknown

    def decode(self, ids: Sequence[int]) -> str:
        """Token ids -> text; the word-boundary token becomes a space and special tokens are dropped."""
        out = bytearray()
        for token_id in ids:
            token_id = int(token_id)
            if 0 <= token_id < self.vocab_size:
                out.extend(self._token_bytes(token_id))
        return bytes(out).decode("utf-8", errors="replace")


def load_tokenizer(path: Union[str, Path, None] = None) -> ByteLevelBPE25k:
    """Load the vocabulary file and check that encoding round-trips."""
    path = Path(path) if path else DEFAULT_VOCAB_PATH
    with open(path, "r", encoding="utf-8") as f:
        vocab = json.load(f)
    if vocab.get("vocab_size") != VOCAB_SIZE or len(vocab["itos"]) != VOCAB_SIZE:
        raise ValueError(f"{path}: expected a {VOCAB_SIZE}-token vocabulary, got {len(vocab['itos'])}")
    tokenizer = ByteLevelBPE25k(vocab["itos"], vocab["merges"])

    probe = "The Supreme Court of India has jurisdiction over constitutional matters."
    if tokenizer.decode(tokenizer.encode(probe)).rstrip() != probe:
        raise ValueError(f"{path}: tokenizer failed the encode/decode round trip")
    return tokenizer
