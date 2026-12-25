"""Phase 4 data: read the court cases and cut each judgment into token windows.

Each case in train.json, dev.json and test.json looks like
    {"id": "1989_75", "text": "<the full judgment>", "label": 0 or 1}
where label 1 means the appeal was allowed. test.json has no labels.

A judgment is usually far longer than the 512 tokens the model reads at once,
so each case becomes up to 8 windows of 512 tokens, spread evenly from the
start of the judgment to its end. This is the windowing from the Phase 4 V2
pipeline, which built the cached arrays that the submitted model trained on.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np

from src.common.cache_source import file_state, made_from
from src.common.json_stream import iter_json_array  # noqa: F401  (re-exported for callers)

WINDOW_TOKENS = 512   # tokens per window (the model's context)
WINDOW_STRIDE = 384   # step between candidate windows, so neighbours overlap by 128
MAX_WINDOWS = 8       # windows kept per case


def iter_cases(path, labelled: bool) -> Iterator[Dict]:
    """Yield each case once, in file order, as {"id", "text"} plus "label" if labelled.

    A repeated id keeps its first copy, as in the original pipeline.
    """
    seen: Dict[str, int] = {}
    for i, row in enumerate(iter_json_array(path)):
        if not isinstance(row, dict) or "id" not in row or "text" not in row:
            raise ValueError(f"{path}: row {i} has no id or text")
        case = {"id": str(row["id"]), "text": row["text"]}
        if labelled:
            label = row.get("label")
            if type(label) is not int or label not in (0, 1):
                raise ValueError(f"{path}: case {case['id']} needs a 0/1 label")
            case["label"] = label
        if case["id"] in seen:
            if labelled and seen[case["id"]] != case["label"]:
                raise ValueError(f"{path}: case {case['id']} appears twice with different labels")
            continue
        seen[case["id"]] = case.get("label", -1)
        yield case


def load_cases(path, labelled: bool, limit: Optional[int] = None) -> List[Dict]:
    """Ids (and labels) of the first `limit` cases, without the judgment text."""
    cases = []
    for case in iter_cases(path, labelled):
        del case["text"]
        cases.append(case)
        if limit is not None and len(cases) >= limit:
            break
    return cases


def select_windows(tokenizer, text: str, window: int = WINDOW_TOKENS, stride: int = WINDOW_STRIDE,
                   max_windows: int = MAX_WINDOWS) -> np.ndarray:
    """Cut one judgment into at most `max_windows` windows of `window` tokens.

    Candidate windows start every `stride` tokens, plus one that ends exactly at
    the last token. If there are more candidates than `max_windows`, evenly
    spaced ones are kept, so the opening, the middle and the final order are
    all represented. A short text gives one window, padded with <pad> (id 0).
    Returns an int32 array of shape (number of windows, window).
    """
    ids = tokenizer.encode(text, add_bos=True) or [tokenizer.bos_token_id]
    if len(ids) <= window:
        starts = [0]
    else:
        candidates = list(range(0, len(ids) - window + 1, stride))
        if candidates[-1] != len(ids) - window:
            candidates.append(len(ids) - window)
        take = min(max_windows, len(candidates))
        picked = sorted(set(np.linspace(0, len(candidates) - 1, take).round().astype(int).tolist()))
        starts = [candidates[i] for i in picked]

    pad = tokenizer.pad_token_id
    rows = []
    for start in starts:
        chunk = ids[start:start + window]
        rows.append(chunk + [pad] * (window - len(chunk)))
    return np.asarray(rows, dtype=np.int32)


def save_windows(path, windows: List[np.ndarray], source: str) -> None:
    """Save as one flat token array plus a per-case window count (no pickling needed).

    `source` is the state of the data file (see src/common/cache_source.py).
    """
    counts = np.array([len(w) for w in windows], dtype=np.int32)
    tokens = np.concatenate(windows, axis=0) if windows else np.zeros((0, WINDOW_TOKENS), np.int32)
    np.savez(path, tokens=tokens.astype(np.int32), counts=counts, source=np.array(source))


def load_windows(path) -> List[np.ndarray]:
    """Load windows saved by save_windows (.npz), or a cache from the original pipeline (.npy).

    The original pipeline pickled its arrays, and loading a pickle can run code,
    so only point this at .npy files you made yourself.
    """
    path = Path(path)
    if path.suffix == ".npy":
        return list(np.load(path, allow_pickle=True))
    data = np.load(path)
    return np.split(data["tokens"], np.cumsum(data["counts"])[:-1])


def find_cache(cache_dir, split: str) -> Optional[Path]:
    """Path of `<split>_windows.npz` (or the original `.npy`) in cache_dir, if either exists."""
    if cache_dir is None:
        return None
    for name in (f"{split}_windows.npz", f"{split}_windows.npy"):
        path = Path(cache_dir) / name
        if path.exists():
            return path
    return None


def load_split(split: str, path, labelled: bool, tokenizer, cache_dir=None, limit: Optional[int] = None,
               log: Callable[[str], None] = print) -> Tuple[List[Dict], List[np.ndarray]]:
    """Read a split's cases and their windows in one pass over the file.

    Each judgment is windowed as soon as it is read and its text dropped, so the
    740 MB training file never sits in memory as text. Tokenizing all 32,000
    training cases takes a while, so with `cache_dir` the windows are saved to
    `<split>_windows.npz` and read back on later runs, unless the data file has
    changed or is another one. A cache always holds the whole split; a --limit
    run reads the first n cases from it, and doesn't write one.
    Returns (cases without text, windows), both in file order.
    """
    cache = find_cache(cache_dir, split)
    if cache is not None and cache.suffix == ".npz" and not made_from(cache, path):
        log(f"{cache} was not made from {path} as it is now; making it again")
        cache = None
    cached = load_windows(cache) if cache else None
    if cached is None:
        log(f"Tokenizing {split} cases into windows...")
    cases, windows = [], []
    for case in iter_cases(path, labelled):
        text = case.pop("text")
        if cached is None:
            windows.append(select_windows(tokenizer, text))
        cases.append(case)
        if cached is None and len(cases) % 5000 == 0:
            log(f"  {len(cases):,} cases windowed")
        if limit is not None and len(cases) >= limit:
            break

    if cached is not None:
        if len(cached) < len(cases) or (limit is None and len(cached) != len(cases)):
            raise ValueError(f"{cache} has {len(cached):,} cases but {path} has {len(cases):,}; delete the stale cache")
        log(f"Loaded {split} windows from {cache}")
        return cases, cached[:len(cases)]
    if cache_dir is not None and limit is None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        save_windows(Path(cache_dir) / f"{split}_windows.npz", windows, file_state(path))
        log(f"Saved {split} windows to {Path(cache_dir) / f'{split}_windows.npz'}")
    return cases, windows
