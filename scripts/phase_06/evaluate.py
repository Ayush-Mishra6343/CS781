r"""Phase 6: score headnotes against the reference summaries.

The course scores Phase 6 by BERTScore F1: each word of the headnote and of the reference
is embedded by a large language model (roberta-large, layer 17), and words are matched
by similarity rather than by exact spelling. ROUGE-1, ROUGE-2 and ROUGE-L (shared words
and word sequences) are printed alongside. These are the settings the submitted run
used for its own checks; Codabench's exact BERTScore settings are not published.

  python scripts/phase_06/evaluate.py --prediction results/phase_06/rebuilt/val_prediction.json \
      --data_file train.json

The prediction file is {id: headnote}; the references are looked up by id. The test
summaries are private, so a test file can only be checked for completeness.
"""

import argparse
import json
import os
import sys

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)
from src.phase_06.data import load_records  # noqa: E402


def parse_args():
    """Command-line options."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prediction", required=True, help="prediction.json: {id: headnote}")
    p.add_argument("--data_file", required=True, help="the JSON the headnotes were written for")
    p.add_argument("--output_json", default=None, help="also save the scores here")
    p.add_argument("--no_bertscore", action="store_true", help="ROUGE only (no roberta-large needed)")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--device", default=None)
    return p.parse_args()


def rouge(predictions, references):
    """Mean ROUGE-1, ROUGE-2 and ROUGE-L F-measures (word stems, as rouge_score's stemmer gives them)."""
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    rows = [scorer.score(ref, pred) for pred, ref in zip(predictions, references)]
    return {name: float(np.mean([r[name].fmeasure for r in rows])) for name in ("rouge1", "rouge2", "rougeL")}


def bertscore(predictions, references, batch_size, device):
    """Mean BERTScore precision, recall and F1 with roberta-large, layer 17, no baseline rescaling."""
    import bert_score
    p, r, f = bert_score.score(predictions, references, model_type="roberta-large", num_layers=17,
                               rescale_with_baseline=False, batch_size=batch_size, device=device, verbose=False)
    return {"bertscore_f1": f.mean().item(), "bertscore_precision": p.mean().item(), "bertscore_recall": r.mean().item()}


def main():
    """Match headnotes to references by id; score them, or check completeness when the file has no references."""
    args = parse_args()
    with open(args.prediction, encoding="utf-8") as f:
        predictions = {str(k): v for k, v in json.load(f).items()}
    records = {r["id"]: r for r in load_records(args.data_file)}
    unknown = sorted(set(predictions) - set(records))
    if unknown:
        sys.exit(f"{len(unknown)} ids are not in {args.data_file}, e.g. {unknown[:3]}")
    empty = [k for k, v in predictions.items() if not str(v).strip()]
    words = sorted(len(str(v).split()) for v in predictions.values())
    print(f"{len(predictions)} headnotes; {len(empty)} empty; words min {words[0]}, "
          f"median {words[len(words) // 2]}, max {words[-1]}")
    ids = [k for k in predictions if str(records[k].get("summary", "")).strip()]
    if not ids:
        missing = sorted(set(records) - set(predictions))
        if missing:
            sys.exit(f"{len(missing)} judgments have no headnote, e.g. {missing[:3]}")
        print(f"{args.data_file} has no reference summaries (test labels are private): checked for completeness only")
        return
    preds, refs = [predictions[k] for k in ids], [records[k]["summary"] for k in ids]
    scores = {"headnotes_scored": len(ids), **rouge(preds, refs)}
    if not args.no_bertscore:
        scores.update(bertscore(preds, refs, args.batch_size, args.device))
    for name, value in scores.items():
        print(f"  {name}: {value:.4f}" if isinstance(value, float) else f"  {name}: {value}")
    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(scores, f, indent=2)


if __name__ == "__main__":
    main()
