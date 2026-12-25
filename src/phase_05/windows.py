"""Phase 5 data: statute-identification cases as fixed-size token windows.

Each case in train/dev/test looks like
    {"id": "123", "text": "<judgment text, names masked as <ENTITY>>", "labels": [1, 2]}
where the labels are the ids (0-99) of the statutes the judgment applies. The
test file has no labels.

The model reads up to 4 windows of 512 tokens per case: the first and the last
512 tokens and evenly spaced ones in between (segment_tokens_into_windows in
dataset.py, unchanged from the trained run). To keep memory low, a split is
stored as three compact arrays:
    tokens   int32 [cases, 4, 512]   token ids, 0 = padding
    lengths  int16 [cases, 4]        real tokens in each window, 0 = no window
    targets  uint8 [cases, 100]      1 where a statute applies (labelled splits)
The float masks the model expects are rebuilt from `lengths` on the GPU
(masks_from_lengths). This takes a third of the memory of the original
float-mask cache and gives the model identical inputs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Optional

import numpy as np
import torch

from src.common.cache_source import file_state, made_from
from src.common.json_stream import iter_json_array
from src.phase_05.dataset import segment_tokens_into_windows

NUM_LABELS = 100
MAX_WINDOWS = 4
WINDOW_LEN = 512


def encode_split(path, tokenizer, labelled: bool, limit: Optional[int] = None,
                 log: Callable[[str], None] = print) -> Dict:
    """Tokenize a split (streamed, one case at a time) into the compact arrays above."""
    ids, tokens, lengths, targets = [], [], [], []
    for row in iter_json_array(path):
        # The trained run encoded without a start token, so this does too.
        w_ids, t_mask, _, _ = segment_tokens_into_windows(
            tokenizer.encode(row.get("text", "")), window_len=WINDOW_LEN, max_windows=MAX_WINDOWS,
            pad_token_id=tokenizer.pad_token_id)
        ids.append(str(row["id"]))
        tokens.append(w_ids.numpy().astype(np.int32))
        lengths.append(t_mask.sum(dim=1).numpy().astype(np.int16))
        if labelled:
            if "labels" not in row:
                raise ValueError(f"{path}: case {row['id']} has no labels")
            target = np.zeros(NUM_LABELS, dtype=np.uint8)
            target[sorted({int(x) for x in row["labels"] if 0 <= int(x) < NUM_LABELS})] = 1
            targets.append(target)
        if len(ids) % 10000 == 0:
            log(f"  {len(ids):,} cases tokenized")
        if limit is not None and len(ids) >= limit:
            break
    return {"ids": ids, "tokens": np.stack(tokens), "lengths": np.stack(lengths),
            "targets": np.stack(targets) if labelled else None}


def load_split(split: str, path, tokenizer, labelled: bool, cache_dir=None, limit: Optional[int] = None,
               log: Callable[[str], None] = print) -> Dict:
    """Return a split's arrays, from `cache_dir/<split>_windows.npz` if it was made from this file.

    Tokenizing the 42,750 training cases takes about 3 minutes, so a full split
    is cached. A cache always holds the whole split: a --limit run reads the
    first n cases from it and never writes one.
    """
    cache = Path(cache_dir) / f"{split}_windows.npz" if cache_dir else None
    if cache is not None and cache.exists() and made_from(cache, path):
        with np.load(cache) as z:
            data = {"ids": [str(x) for x in z["ids"]], "tokens": z["tokens"], "lengths": z["lengths"],
                    "targets": z["targets"] if "targets" in z.files else None}
        if labelled and data["targets"] is None:
            raise ValueError(f"{cache} has no labels; delete it and rerun")
        n = len(data["ids"]) if limit is None else min(limit, len(data["ids"]))
        log(f"Loaded {split} windows from {cache}")
        return {k: (v[:n] if v is not None else None) for k, v in data.items()}

    log(f"Tokenizing {split} cases into windows...")
    data = encode_split(path, tokenizer, labelled, limit, log)
    if cache is not None and limit is None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        arrays = {"source": np.array(file_state(path)), "ids": np.array(data["ids"]), "tokens": data["tokens"],
                  "lengths": data["lengths"]}
        if data["targets"] is not None:
            arrays["targets"] = data["targets"]
        np.savez(cache, **arrays)
        log(f"Saved {split} windows to {cache}")
    return data


def masks_from_lengths(lengths: torch.Tensor, window_len: int = WINDOW_LEN):
    """(batch, windows) lengths -> float token mask (batch, windows, window_len) and window mask (batch, windows)."""
    positions = torch.arange(window_len, device=lengths.device)
    token_mask = (positions < lengths.unsqueeze(-1)).float()
    window_mask = (lengths > 0).float()
    return token_mask, window_mask
