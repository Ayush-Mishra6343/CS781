"""Phase 4 scoring and the rank-average blend that produced the submitted predictions.

Each model gives every case a probability that the appeal was allowed. The
models' probabilities aren't on the same scale, so the blend first turns each
model's scores into ranks between 0 and 1, then takes a weighted average.
A case is predicted "allowed" when its blended rank reaches the threshold.

The submitted run (Codabench 1009439) used these weights and threshold, from
the original finalize_0p70_deliverable.py. They were chosen by looking at the
dev set, so the blend's dev score is optimistic.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import rankdata

SUBMITTED_WEIGHTS = {"hlg": 0.85, "v2_improved": 0.11, "v1_adapter": 0.03, "v4_lora": 0.01}
SUBMITTED_THRESHOLD = 0.560

# Thresholds searched when calibrating a single model on dev (as in the original training script).
THRESHOLD_GRID = np.arange(0.20, 0.801, 0.005)


def class_scores(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict:
    """Precision, recall and F1 for each class, plus macro-F1 and accuracy."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    out: Dict = {}
    f1s = []
    for c in (0, 1):
        tp = int(np.sum((y_pred == c) & (y_true == c)))
        fp = int(np.sum((y_pred == c) & (y_true != c)))
        fn = int(np.sum((y_pred != c) & (y_true == c)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        out[str(c)] = {"precision": precision, "recall": recall, "f1": f1, "support": int(np.sum(y_true == c))}
        f1s.append(f1)
    out["macro_f1"] = float(np.mean(f1s))
    out["accuracy"] = float(np.mean(y_true == y_pred)) if len(y_true) else 0.0
    return out


def best_threshold(y_true: Sequence[int], scores: Sequence[float], grid: np.ndarray = THRESHOLD_GRID) -> Tuple[float, float, float]:
    """Try every threshold in `grid` at once; return (macro-F1, threshold, accuracy) of the best."""
    y = np.asarray(y_true)[:, None]
    pred = np.asarray(scores)[:, None] >= grid[None, :]         # (cases, thresholds)
    tp1 = np.count_nonzero(pred & (y == 1), axis=0)
    fp1 = np.count_nonzero(pred & (y == 0), axis=0)
    fn1 = np.count_nonzero(~pred & (y == 1), axis=0)
    tp0 = np.count_nonzero(~pred & (y == 0), axis=0)
    f1_1 = 2.0 * tp1 / np.maximum(2 * tp1 + fp1 + fn1, 1e-12)
    f1_0 = 2.0 * tp0 / np.maximum(2 * tp0 + fn1 + fp1, 1e-12)  # class 0: fp0 = fn1, fn0 = fp1
    macro = (f1_0 + f1_1) / 2.0
    i = int(np.argmax(macro))
    accuracy = float(np.mean(pred[:, i] == (y[:, 0] == 1)))
    return float(macro[i]), float(grid[i]), accuracy


def read_probabilities(path, ids: Sequence[str]) -> np.ndarray:
    """Read one model's P(allowed) for the cases in `ids`, in that order.

    .csv files need an "id" column and a "prob_1" (or "prob_class_1") column.
    .npy files hold bare probabilities, assumed to be in the cases file's order.
    """
    path = Path(path)
    if path.suffix == ".npy":
        probs = np.load(path).astype(float)
        if len(probs) != len(ids):
            raise ValueError(f"{path}: {len(probs)} probabilities for {len(ids)} cases")
        return probs
    with open(path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    column = next((c for c in ("prob_1", "prob_class_1") if rows and c in rows[0]), None)
    if column is None:
        raise ValueError(f"{path}: no prob_1 or prob_class_1 column")
    by_id = {str(r["id"]): float(r[column]) for r in rows}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise ValueError(f"{path}: no probability for {len(missing)} cases, e.g. {missing[:3]}")
    return np.array([by_id[i] for i in ids])


def rank_blend(probabilities: Dict[str, np.ndarray], weights: Dict[str, float]) -> np.ndarray:
    """Weighted average of each model's ranks (ties share the average rank), scaled to 0-1.

    Sums in the order the models are listed, so the floating-point result matches
    the original script exactly.
    """
    blended = None
    for name, w in weights.items():
        p = probabilities[name]
        term = w * (rankdata(p) / len(p))
        blended = term if blended is None else blended + term
    return blended


def to_prediction_list(ids: Sequence[str], labels: Sequence[int]) -> List[Dict]:
    """Codabench format: [{"id": ..., "pred": 0 or 1}, ...] in test-file order."""
    return [{"id": str(i), "pred": int(p)} for i, p in zip(ids, labels)]
