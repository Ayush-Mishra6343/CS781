"""Phase 4 scoring: macro-F1 of allowed/dismissed predictions against labelled cases.

  python scripts/phase_04/evaluate.py --prediction_file prediction.json --ground_truth_file data/phase_04/dev.json
  python scripts/phase_04/evaluate.py --probabilities dev_probabilities.csv --ground_truth_file data/phase_04/dev.json

The second form also searches for the threshold with the best macro-F1 (0.20 to
0.80 in steps of 0.005), the way each training epoch is calibrated. The test
labels are held by Codabench, so only dev can be scored locally.
"""

import argparse
import json
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)
from src.phase_04.data import load_cases  # noqa: E402
from src.phase_04.ensemble import best_threshold, class_scores, read_probabilities  # noqa: E402


def main():
    """Macro-F1 of predicted labels (or of probabilities at a threshold) against a labelled split."""
    p = argparse.ArgumentParser(description="Phase 4 evaluation (macro-F1)")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--prediction_file", help='JSON list of {"id": ..., "pred": 0 or 1}')
    group.add_argument("--probabilities", help="CSV with id and prob_1 / prob_class_1, or .npy in case order")
    p.add_argument("--ground_truth_file", required=True, help="labelled cases, e.g. dev.json")
    p.add_argument("--threshold", type=float, default=None, help="with --probabilities: fixed threshold instead of a search")
    p.add_argument("--output_json", default=None)
    args = p.parse_args()

    cases = load_cases(args.ground_truth_file, labelled=True)
    gold = {c["id"]: c["label"] for c in cases}

    if args.prediction_file:
        with open(args.prediction_file, "r", encoding="utf-8") as f:
            rows = json.load(f)
        preds = {str(r["id"]): int(r["pred"]) for r in rows}
        ids = [i for i in gold if i in preds]
        if not ids:
            raise SystemExit("No predicted ids match the ground truth file (test labels aren't public).")
        if len(ids) < len(gold):
            print(f"[note] {len(gold) - len(ids)} labelled cases have no prediction and are skipped")
        report = class_scores([gold[i] for i in ids], [preds[i] for i in ids])
    else:
        ids = list(gold)
        probs = read_probabilities(args.probabilities, ids)
        y = [gold[i] for i in ids]
        if args.threshold is None:
            _, threshold, _ = best_threshold(y, probs)
        else:
            threshold = args.threshold
        report = class_scores(y, (probs >= threshold).astype(int))
        report["threshold"] = threshold

    print(f"Cases: {len(ids):,}")
    for c, name in (("0", "dismissed"), ("1", "allowed")):
        s = report[c]
        print(f"  {name:9s} precision {s['precision']:.4f}  recall {s['recall']:.4f}  F1 {s['f1']:.4f}  (n={s['support']})")
    extra = f" at threshold {report['threshold']:.3f}" if "threshold" in report else ""
    print(f"Macro-F1 {report['macro_f1']:.4f} | accuracy {report['accuracy']:.4f}{extra}")
    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
