"""Phase 3: score a prediction file against labelled data.

  python scripts/phase_03/evaluate.py --prediction results/phase_03/dev_prediction.json \
      --data_dir data/phase_03 --split dev

The prediction file has the Codabench format, {document id: [role, ...]}.
Prints macro precision, recall and F1 over all 13 roles for each domain, the
mean of the CL and IT F1 (the score the notebooks picked models by) and the
score over all sentences pooled. The test labels are private, so a test file
can only be checked for completeness here; Codabench scores it.
"""

import argparse
import json
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)
from src.phase_03.data import DOMAINS, load_label_vocab, load_splits  # noqa: E402
from src.phase_03.metrics import scores  # noqa: E402


def main():
    """Check every judgment has one role per sentence; with labels (dev), print macro-F1 over the 13 roles."""
    p = argparse.ArgumentParser(description="Phase 3: score rhetorical-role predictions")
    p.add_argument("--prediction", required=True, help="prediction.json: {document id: [role, ...]}")
    p.add_argument("--data_dir", default=os.path.join("data", "phase_03"))
    p.add_argument("--split", default="dev", choices=["dev", "train", "test"])
    p.add_argument("--output_json", default=None, help="also save the scores here")
    args = p.parse_args()

    label_to_id = load_label_vocab(args.data_dir)
    docs = load_splits(args.data_dir, args.split, label_to_id)
    with open(args.prediction, encoding="utf-8") as f:
        predictions = json.load(f)

    problems = []
    for domain in DOMAINS:
        for doc in docs[domain]:
            roles = predictions.get(doc["id"])
            if roles is None:
                problems.append(f"{doc['id']}: missing")
            elif len(roles) != len(doc["sentences"]):
                problems.append(f"{doc['id']}: {len(roles)} roles for {len(doc['sentences'])} sentences")
            elif set(roles) - set(label_to_id):
                problems.append(f"{doc['id']}: unknown roles {sorted(set(roles) - set(label_to_id))}")
    extra = set(predictions) - {d["id"] for domain in DOMAINS for d in docs[domain]}
    if extra:
        problems.append(f"{len(extra)} documents not in the {args.split} split")
    if problems:
        raise SystemExit("The prediction file doesn't match the data:\n  " + "\n  ".join(problems[:20]))

    n_docs = sum(len(docs[d]) for d in DOMAINS)
    if any(doc["labels"] is None for d in DOMAINS for doc in docs[d]):
        print(f"{args.prediction}: complete ({n_docs} documents); the {args.split} labels are private")
        return

    gold = {d: [y for doc in docs[d] for y in doc["labels"]] for d in DOMAINS}
    pred = {d: [label_to_id[r] for doc in docs[d] for r in predictions[doc["id"]]] for d in DOMAINS}
    result = scores(gold, pred, len(label_to_id))
    for name in list(DOMAINS) + ["pooled"]:
        s = result[name]
        print(f"{name:>6}: macro-F1 {s['macro_f1']:.4f} | precision {s['macro_precision']:.4f} "
              f"| recall {s['macro_recall']:.4f}")
    print(f"mean of CL and IT macro-F1: {result['mean_domain_macro_f1']:.4f}")
    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
