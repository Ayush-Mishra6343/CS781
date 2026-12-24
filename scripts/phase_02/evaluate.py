r"""Phase 2: score a prediction.json with strict span matching (course document, section 8.4).

A predicted span counts only if its start, end and label all match a
reference span exactly. Primary score: strict macro-F1, the mean of the 12
per-label F1 scores; secondary: strict macro precision and macro recall.
The rules are in src/phase_02/metrics.py.

The file is checked first, as the course document describes the format: an
object of doc_id -> list of [start, end, label] (an optional fourth field,
the entity text, is ignored), integer offsets with start < end, and one of
the 12 labels. Documents with no predictions score as all misses.

Example (score the held-out fold of a cross-check):
  python scripts/phase_02/evaluate.py --ground_truth_file fold2-gold.json \
      --prediction_file results/phase_02/rebuilt/prediction.json --text_file fold2-text.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from src.phase_02.data import LABELS, check_spans, read_gold, read_texts  # noqa: E402
from src.phase_02.metrics import format_scores, strict_span_scores  # noqa: E402


def read_predictions(path: str, labels=LABELS):
    """Read and strictly check a prediction file; returns {doc_id: [(start, end, label)]}."""
    with open(path, encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict):
        raise SystemExit(f"{path} should hold a JSON object keyed by document id")
    known, predictions, problems = set(labels), {}, []
    for doc_id, entities in raw.items():
        if not isinstance(entities, list):
            problems.append((doc_id, "not a list"))
            continue
        spans = []
        for entity in entities:
            if not (isinstance(entity, list) and len(entity) in (3, 4)):
                problems.append((doc_id, entity, "should be [start, end, label]"))
                continue
            start, end, label = entity[:3]
            # type() rather than isinstance(), so true/false and 3.0 are rejected
            if type(start) is not int or type(end) is not int or not 0 <= start < end:
                problems.append((doc_id, entity, "offsets must be integers with 0 <= start < end"))
            elif label not in known:
                problems.append((doc_id, entity, "unknown label"))
            else:
                spans.append((start, end, label))
        predictions[str(doc_id)] = spans
    if problems:
        raise SystemExit(f"{len(problems)} invalid predictions in {path}, for example {problems[:5]}")
    return predictions


def main():
    """Read gold and predicted spans, warn about missing, extra or duplicate ones, and print strict span scores."""
    p = argparse.ArgumentParser(description="Phase 2: strict span scoring")
    p.add_argument("--ground_truth_file", required=True, help="{doc_id: [[start, end, label, text], ...]}")
    p.add_argument("--prediction_file", required=True, help="{doc_id: [[start, end, label], ...]}")
    p.add_argument("--text_file", default=None, help="the documents' text, to check every offset")
    p.add_argument("--output_json", default=None, help="also save the scores here")
    args = p.parse_args()

    gold = read_gold(args.ground_truth_file)
    predictions = read_predictions(args.prediction_file)
    doc_ids = list(gold)
    missing = [d for d in doc_ids if d not in predictions]
    extra = [d for d in predictions if d not in gold]
    if missing:
        print(f"Warning: {len(missing)} documents have no predictions (scored as all misses): {missing[:5]}")
    if extra:
        print(f"Warning: ignoring {len(extra)} documents that aren't in the ground truth: {extra[:5]}")
    duplicates = sum(n - 1 for spans in predictions.values() for n in Counter(spans).values() if n > 1)
    if duplicates:
        print(f"Warning: {duplicates} repeated spans; each repeat counts as a false positive")
    if args.text_file:
        texts = read_texts(args.text_file)
        check_spans(texts, gold, what="reference spans")
        check_spans(texts, {d: s for d, s in predictions.items() if d in gold}, what="predictions")

    scores = strict_span_scores(gold, predictions, LABELS, doc_ids)
    print(format_scores(scores))
    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as handle:
            json.dump(scores, handle, indent=2)


if __name__ == "__main__":
    main()
