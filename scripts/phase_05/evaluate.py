"""Phase 5: score statute predictions exactly as the course's evaluate_phase5.py does.

Macro-F1 is the official metric: the F1 of each statute, averaged with equal
weight, so a rare statute counts as much as a common one. Micro-F1 (every
yes/no decision pooled) and subset accuracy (the whole set exactly right) are
reported too.

Score a prediction file:
  python scripts/phase_05/evaluate.py --ground_truth_file data/phase_05/dev.json \
      --prediction_file prediction.json
Score probabilities, searching the threshold the way training does:
  python scripts/phase_05/evaluate.py --ground_truth_file data/phase_05/dev.json \
      --probabilities checkpoints/phase_05/dev_probabilities.npy

--ground_truth_file takes the labelled split ([{"id", "text", "labels"}]) or
the evaluator's truth format ([{"id", "gold"}]). --probabilities takes a .npy
array in ground-truth order or a JSON list of {"id", "probabilities"}.

As in the official evaluator, the number of statutes is the largest gold id
+ 1, and the prediction ids must be exactly the ground-truth ids. Pass
--num_labels 100 when scoring a small subset that lacks some statutes.
"""

import argparse
import json
import os
import sys

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)
from src.common.json_stream import iter_json_array  # noqa: E402
from src.phase_05.evaluate import find_best_global_threshold, format_predictions  # noqa: E402


def read_truth(path):
    """{id: sorted gold statute ids}, in file order. Streams, so the case texts are never all in memory."""
    truth = {}
    for row in iter_json_array(path):
        doc_id = str(row["id"])
        if doc_id in truth:
            raise ValueError(f"duplicate id in ground truth: {doc_id}")
        gold = row["gold"] if "gold" in row else row["labels"]
        truth[doc_id] = sorted({int(x) for x in gold})
    if not truth:
        raise ValueError(f"no records in {path}")
    return truth


def to_matrix(label_lists, num_labels):
    """Lists of statute ids -> 0/1 matrix [cases, num_labels]."""
    m = np.zeros((len(label_lists), num_labels), dtype=np.uint8)
    for i, labels in enumerate(label_lists):
        m[i, labels] = 1
    return m


def score(truth, predictions, num_labels=None):
    """Official metrics. `predictions` is the Codabench list [{"id", "pred"}]."""
    n = num_labels or max((max(g) for g in truth.values() if g), default=-1) + 1
    pred = {}
    for i, row in enumerate(predictions):
        labels = row["pred"]
        if row["id"] in pred or len(set(labels)) != len(labels):
            raise ValueError(f"prediction {i}: duplicate id or duplicate statute")
        if any(isinstance(x, bool) or not isinstance(x, int) or not 0 <= x < n for x in labels):
            raise ValueError(f"prediction {i}: statute ids must be integers in [0, {n})")
        pred[row["id"]] = labels
    if set(pred) != set(truth):
        raise ValueError(f"id mismatch: {len(set(truth) - set(pred))} missing, {len(set(pred) - set(truth))} extra")
    y_true = to_matrix(list(truth.values()), n)
    y_pred = to_matrix([pred[k] for k in truth], n)
    return {"examples": len(truth), "labels": n,
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
            "subset_accuracy": float(accuracy_score(y_true, y_pred)),
            "mean_predicted_statutes": float(y_pred.sum(1).mean()),
            "empty_predictions": int((y_pred.sum(1) == 0).sum())}


def read_probabilities(path, ids):
    """[cases, 100] probabilities aligned to `ids`."""
    if path.endswith(".npy"):
        probs = np.load(path)
        if len(probs) != len(ids):
            raise ValueError(f"{path} has {len(probs)} rows; the ground truth has {len(ids)} cases")
        return probs
    by_id = {str(r["id"]): r["probabilities"] for r in iter_json_array(path)}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} ground-truth ids have no probabilities, e.g. {missing[0]}")
    return np.array([by_id[i] for i in ids], dtype=np.float32)


def main():
    """Official macro-F1 of statute predictions, or of probabilities at a threshold (searched on the grid if not given)."""
    p = argparse.ArgumentParser(description="Phase 5: official macro-F1 for statute predictions")
    p.add_argument("--ground_truth_file", required=True)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--prediction_file", help='[{"id": ..., "pred": [...]}]')
    src.add_argument("--probabilities", help=".npy in ground-truth order, or JSON [{id, probabilities}]")
    p.add_argument("--threshold", type=float, default=None, help="with --probabilities: use this instead of searching")
    p.add_argument("--num_labels", type=int, default=None, help="default: largest gold id + 1, as the official evaluator")
    p.add_argument("--output_json", default=None, help="also write the scores here")
    args = p.parse_args()

    truth = read_truth(args.ground_truth_file)
    ids = list(truth)
    if args.prediction_file:
        with open(args.prediction_file, "r", encoding="utf-8") as f:
            predictions = json.load(f)
        result = score(truth, predictions, args.num_labels)
    else:
        probs = read_probabilities(args.probabilities, ids)
        threshold = args.threshold
        if threshold is None:  # the grid training uses: 35 steps from 0.05 to 0.90
            y_true = to_matrix(list(truth.values()), probs.shape[1])
            threshold, _, _ = find_best_global_threshold(y_true, probs)
        result = score(truth, format_predictions(ids, probs, thresholds=threshold), args.num_labels)
        result["threshold"] = float(threshold)

    for key, value in result.items():
        print(f"{key:>24}: {value:.6f}" if isinstance(value, float) else f"{key:>24}: {value}")
    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
