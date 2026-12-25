"""Turn a judgment into model inputs with exact character-level targets.

The Phase 1 model reads BPE tokens, but Phase 2 is scored on exact character
offsets, and an entity edge often falls inside a token (for example "1956),"
can be a single token). So, as in the submitted notebook, the model tags
every character instead of every token:

  1. Tokenize the document and record which characters each token came from.
  2. Cut the tokens into windows of 1,024 (the model's context length) that
     overlap by 512, so every token is seen with context on both sides.
  3. Give each character of a window three inputs: its character id, the
     window token that holds it, and its position inside that token.
     Spaces belong to no token, so they borrow the nearest one.
  4. Targets: B-<label> on an entity's first character, I-<label> on the
     rest, O elsewhere. Entities cut by the window edge, and overlapping
     (nested) entities, get -100 so the loss skips them rather than learning
     a wrong boundary.

Arrays are stored in small integer types (about a quarter of the memory of
int64) and widened when a batch is built.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from src.phase_02.data import LABELS, Span

IGNORE_INDEX = -100       # target value the loss skips
CHAR_PAD_ID = 0           # character id for padding
CHAR_UNK_ID = 1           # character id for anything unseen in training
MAX_CHAR_POSITION = 32    # a character's position inside its token is capped at 31
WINDOW_TOKENS = 1024      # the Phase 1 model's context length
WINDOW_OVERLAP = 512      # each window starts 512 tokens after the previous one


def bio_tags(labels: Sequence[str] = LABELS) -> List[str]:
    """O, then B-<label> for every label, then I-<label>: 25 tags for 12 labels."""
    return ["O"] + [f"B-{label}" for label in labels] + [f"I-{label}" for label in labels]


def build_char_vocab(texts: Iterable[str]) -> Dict[str, int]:
    """Character ids from the training documents only, numbered 2, 3, ... in
    sorted order. 0 is padding; 1 stands for any character not seen in training."""
    chars: Set[str] = set()
    for text in texts:
        chars.update(text)
    return {ch: i + 2 for i, ch in enumerate(sorted(chars))}


class OffsetTokenizer:
    """Phase 1 BPE tokenization that also records the characters behind each token.

    The ids are exactly tokenizer.encode(text). A token's offsets are the
    [start, end) characters whose bytes it holds; the end-of-word token
    <wb> on its own holds none (None). A character stored as several UTF-8
    bytes can be split over two tokens, and then both cover it, as in the
    notebook. Results are cached per word, since judgments repeat words.
    """

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self._word = lru_cache(maxsize=200_000)(self._word_uncached)

    def _word_uncached(self, word: str):
        ids = self.tokenizer._encode_word(word)  # the tokenizer's own cached ids, ending in <wb>
        byte_to_char = [i for i, ch in enumerate(word) for _ in ch.encode("utf-8")]
        spans, used, last = [], 0, len(ids) - 1
        for k, token_id in enumerate(ids):
            n_bytes = len(self.tokenizer._token_bytes(token_id))
            if k == last:
                n_bytes -= 1  # the last token ends with <wb>, which holds no character
            if n_bytes <= 0:
                spans.append(None)
            else:
                spans.append((byte_to_char[used], byte_to_char[used + n_bytes - 1] + 1))
                used += n_bytes
        if used != len(byte_to_char):
            raise AssertionError(f"Token bytes don't add up to the word {word!r}")
        return ids, tuple(spans)

    def encode(self, text: str) -> Tuple[List[int], List[Optional[Tuple[int, int]]]]:
        """Return (token_ids, offsets); offsets[i] is (start, end) in text, or None."""
        matches = list(re.finditer(r"\S+", text))
        # The tokenizer splits with str.split(); refuse if the regex disagrees,
        # because every offset would then be wrong.
        if [m.group(0) for m in matches] != text.split():
            raise RuntimeError("Regex word split differs from str.split(); offsets would be unsafe")
        ids: List[int] = []
        offsets: List[Optional[Tuple[int, int]]] = []
        for match in matches:
            word_ids, word_spans = self._word(match.group(0))
            base = match.start()
            ids.extend(word_ids)
            offsets.extend(None if span is None else (base + span[0], base + span[1]) for span in word_spans)
        return ids, offsets


def find_conflicts(entities: Sequence[Span]) -> Set[int]:
    """Indexes of entities that overlap another entity. One tag per character
    can't represent nested spans, so these entities are masked out."""
    conflicts: Set[int] = set()
    ordered = sorted(enumerate(entities), key=lambda item: (item[1][0], item[1][1]))
    for pos, (i, (_start_a, end_a, _label_a)) in enumerate(ordered):
        for j, (start_b, _end_b, _label_b) in ordered[pos + 1:]:
            if start_b >= end_a:
                break  # sorted by start, so no later entity can overlap entity i
            conflicts.update((i, j))
    return conflicts


def character_targets(entities: Sequence[Span], conflicts: Set[int], char_start: int, char_end: int,
                      tag_to_id: Dict[str, int]) -> np.ndarray:
    """BIO tag ids for document characters [char_start, char_end)."""
    length = char_end - char_start
    targets = np.zeros(length, dtype=np.int8)  # 0 is O
    ignore = np.zeros(length, dtype=bool)
    for index, (start, end, label) in enumerate(entities):
        lo, hi = max(start, char_start), min(end, char_end)
        if lo >= hi:
            continue  # not in this window
        if start < char_start or end > char_end or index in conflicts:
            ignore[lo - char_start:hi - char_start] = True  # cut by the window edge, or nested
            continue
        targets[start - char_start] = tag_to_id[f"B-{label}"]
        targets[start - char_start + 1:end - char_start] = tag_to_id[f"I-{label}"]
    targets[ignore] = IGNORE_INDEX
    return targets


def map_characters_to_tokens(offsets: Sequence[Optional[Tuple[int, int]]], char_start: int, char_end: int):
    """For document characters [char_start, char_end): the window token that
    holds each one, and the character's position inside it (capped at 31).

    Characters in no token (spaces) borrow the nearest token, the left one on
    a tie. That only decides which token's features a space sees; its target
    stays exact. Returns (None, None) if no token covers any character.
    """
    length = char_end - char_start
    token_of = [-1] * length
    position = [0] * length
    for token_index, span in enumerate(offsets):
        if span is None or span[0] >= span[1]:
            continue
        token_start, token_end = span
        for char in range(max(token_start, char_start), min(token_end, char_end)):
            local = char - char_start
            if token_of[local] == -1:  # first token wins when a character is split over two
                token_of[local] = token_index
                position[local] = min(char - token_start, MAX_CHAR_POSITION - 1)
    token_of_arr = np.asarray(token_of, dtype=np.int64)
    position_arr = np.asarray(position, dtype=np.int64)
    covered = np.flatnonzero(token_of_arr >= 0)
    if covered.size == 0:
        return None, None
    missing = np.flatnonzero(token_of_arr < 0)
    if missing.size:
        # nearest covered character on each side (same as bisect_left in the notebook)
        insert = np.searchsorted(covered, missing)
        left = covered[np.maximum(insert - 1, 0)]
        right = covered[np.minimum(insert, covered.size - 1)]
        has_left, has_right = insert > 0, insert < covered.size
        use_left = has_left & (~has_right | (missing - left <= right - missing))
        source = np.where(use_left, left, right)
        token_of_arr[missing] = token_of_arr[source]
        position_arr[missing] = position_arr[source]
    return token_of_arr.astype(np.int16), position_arr.astype(np.int8)


def build_windows(doc_ids: Sequence[str], texts: Dict[str, str], gold: Optional[Dict[str, List[Span]]],
                  offset_tokenizer: OffsetTokenizer, char_to_id: Dict[str, int], tag_to_id: Dict[str, int],
                  window_tokens: int = WINDOW_TOKENS, overlap: int = WINDOW_OVERLAP) -> List[dict]:
    """Cut each document into overlapping token windows with per-character
    inputs and targets (all O for unlabelled documents). One dict per window."""
    if not 0 <= overlap < window_tokens:
        raise ValueError("overlap must be at least 0 and smaller than window_tokens")
    step = window_tokens - overlap
    samples = []
    for doc_id in doc_ids:
        text = texts.get(doc_id, "")
        if not text:
            continue
        entities = list(gold.get(doc_id, ())) if gold else []
        conflicts = find_conflicts(entities)
        ids, offsets = offset_tokenizer.encode(text)
        start = 0
        while start < len(ids):
            end = min(start + window_tokens, len(ids))
            window_offsets = offsets[start:end]
            spans = [span for span in window_offsets if span is not None]
            if spans:
                char_start = min(s for s, _ in spans)
                char_end = max(e for _, e in spans)
                token_of, position = map_characters_to_tokens(window_offsets, char_start, char_end)
                if token_of is not None:
                    samples.append({
                        "document_id": doc_id,
                        "char_start": char_start,
                        "input_ids": np.asarray(ids[start:end], dtype=np.int32),
                        "char_ids": np.fromiter((char_to_id.get(ch, CHAR_UNK_ID) for ch in text[char_start:char_end]),
                                                dtype=np.int32, count=char_end - char_start),
                        "char_to_token": token_of,
                        "char_positions": position,
                        "char_labels": character_targets(entities, conflicts, char_start, char_end, tag_to_id),
                    })
            if end == len(ids):
                break
            start += step
    return samples


def collate_windows(batch: List[dict], pad_token_id: int = 0) -> dict:
    """Pad windows into batch tensors. Padding goes on the right; with the
    model's causal attention, real tokens never look at the padding."""
    if not batch:
        raise ValueError("Cannot build an empty batch")
    n = len(batch)
    max_tokens = max(len(sample["input_ids"]) for sample in batch)
    max_chars = max(len(sample["char_ids"]) for sample in batch)
    input_ids = torch.full((n, max_tokens), int(pad_token_id), dtype=torch.long)
    char_ids = torch.full((n, max_chars), CHAR_PAD_ID, dtype=torch.long)
    char_to_token = torch.zeros((n, max_chars), dtype=torch.long)
    char_positions = torch.zeros((n, max_chars), dtype=torch.long)
    char_labels = torch.full((n, max_chars), IGNORE_INDEX, dtype=torch.long)
    char_mask = torch.zeros((n, max_chars), dtype=torch.float32)
    for row, sample in enumerate(batch):
        tokens, chars = len(sample["input_ids"]), len(sample["char_ids"])
        input_ids[row, :tokens] = torch.from_numpy(sample["input_ids"])
        char_ids[row, :chars] = torch.from_numpy(sample["char_ids"])
        char_to_token[row, :chars] = torch.from_numpy(sample["char_to_token"])
        char_positions[row, :chars] = torch.from_numpy(sample["char_positions"])
        char_labels[row, :chars] = torch.from_numpy(sample["char_labels"])
        char_mask[row, :chars] = 1.0
    return {
        "input_ids": input_ids,
        "char_ids": char_ids,
        "char_to_token": char_to_token,
        "char_positions": char_positions,
        "char_labels": char_labels,
        "char_mask": char_mask,
        "document_ids": [sample["document_id"] for sample in batch],
        "char_starts": [int(sample["char_start"]) for sample in batch],
        "char_lengths": [len(sample["char_ids"]) for sample in batch],
    }
