"""Phase 07: Prior Case Retrieval scoring (Micro-F1@K, the Codabench metric).

    python scripts/phase_07/evaluate.py --prediction_file preds.json --qrels_file dev.json

The answers file may be the dev split itself ({qid: {"relevant_candidates": [...]}})
or a plain {qid: [cid, ...]} mapping. Test answers are private to Codabench.
"""

import argparse
import json
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)
from src.phase_07.model import evaluate_retrieval  # noqa: E402


def _resolve(path):
    if path and not os.path.exists(path) and os.path.exists(os.path.join(REPO, path)):
        return os.path.join(REPO, path)
    return path


def main():
    """Micro precision, recall and F1 at K (the Codabench metric), plus MRR, against the relevance lists."""
    parser = argparse.ArgumentParser(description="Phase 07 evaluation")
    parser.add_argument("--prediction_file", type=str, required=True, help="{qid: [cid, ...]} JSON")
    parser.add_argument("--qrels_file", type=str, required=True, help="Answers JSON")
    parser.add_argument("--k", type=int, default=7)
    parser.add_argument("--output_json", type=str, default=None)
    args = parser.parse_args()

    pred_path, qrels_path = _resolve(args.prediction_file), _resolve(args.qrels_file)
    for p in (pred_path, qrels_path):
        if not os.path.exists(p):
            sys.exit(f"[ERROR] File not found: {p}")
    with open(pred_path, "r", encoding="utf-8") as f:
        preds = json.load(f)
    with open(qrels_path, "r", encoding="utf-8") as f:
        qrels = json.load(f)

    m = evaluate_retrieval(preds, qrels, k=args.k)
    if m["Total_Golds"] == 0:
        sys.exit(f"[ERROR] {qrels_path} has no answers (relevant_candidates), so there is nothing to score.")
    k = args.k
    missing = [q for q in qrels if q not in preds]
    print(f"=== Phase 07 evaluation (K={k}) ===")
    print(f"Queries:          {m['Num_Queries']} ({len(missing)} without predictions)")
    print(f"Relevant pairs:   {m['Total_Golds']}")
    print(f"True positives:   {m['Total_TP']} of {m['Total_Preds']} predictions")
    print(f"Precision@{k}:     {m[f'Micro_P@{k}']:.4f}")
    print(f"Recall@{k}:        {m[f'Micro_R@{k}']:.4f}")
    print(f"Micro-F1@{k}:      {m[f'Micro_F1@{k}']:.4f}")
    print(f"MRR:              {m['MRR']:.4f}")
    if args.output_json:
        summary = {key: val for key, val in m.items() if key != "Per_Query"}
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
