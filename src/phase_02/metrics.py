"""Strict span scoring for Phase 2, as the course document (section 8.4) defines it.

A predicted entity is correct only if its document, start offset, end offset
and label all match a reference entity. For each of the 12 labels:

    precision = correct / predicted      recall = correct / reference
    F1 = 2 * precision * recall / (precision + recall)    (0 if undefined)

The primary score, strict macro-F1, is the plain mean of the 12 per-label F1
scores, so a rare label such as WIT counts as much as DATE. Macro precision
and macro recall are the secondary scores. Spans are counted as a multiset:
predicting the same span twice gives one hit and one false positive.

The same rules as the submitted notebook's strict_span_metrics; the course's
own scorer is private, so this is a local check, not the leaderboard.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Sequence

from src.phase_02.data import LABELS, Span


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _f1(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def strict_span_scores(gold: Dict[str, List[Span]], predictions: Dict[str, List[Span]],
                       labels: Sequence[str] = LABELS,
                       document_ids: Optional[Sequence[str]] = None) -> dict:
    """Score predictions against gold spans. Both map doc_id -> [(start, end, label)].

    document_ids: the documents to score (default: every id in either map).
    A document with no predictions simply scores as all misses.
    """
    ids = [str(d) for d in document_ids] if document_ids is not None else sorted(set(gold) | set(predictions))
    gold_count: Counter = Counter()
    pred_count: Counter = Counter()
    for doc_id in ids:
        for start, end, label in gold.get(doc_id, ()):
            gold_count[(doc_id, int(start), int(end), str(label))] += 1
        for start, end, label in predictions.get(doc_id, ()):
            pred_count[(doc_id, int(start), int(end), str(label))] += 1
    hits = gold_count & pred_count  # multiset intersection

    def total_by_label(counter: Counter) -> Counter:
        """Add up span counts per entity label."""
        totals: Counter = Counter()
        for (_doc, _start, _end, label), n in counter.items():
            totals[label] += n
        return totals

    n_gold, n_pred, n_hit = total_by_label(gold_count), total_by_label(pred_count), total_by_label(hits)
    per_label = {}
    for label in labels:
        tp, fp, fn = n_hit[label], n_pred[label] - n_hit[label], n_gold[label] - n_hit[label]
        precision, recall = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
        per_label[label] = {"tp": tp, "fp": fp, "fn": fn, "support": n_gold[label],
                            "precision": precision, "recall": recall, "f1": _f1(precision, recall)}

    count = max(len(labels), 1)
    tp_all = sum(row["tp"] for row in per_label.values())
    fp_all = sum(row["fp"] for row in per_label.values())
    fn_all = sum(row["fn"] for row in per_label.values())
    micro_p, micro_r = _ratio(tp_all, tp_all + fp_all), _ratio(tp_all, tp_all + fn_all)
    return {
        "strict_macro_f1": sum(row["f1"] for row in per_label.values()) / count,
        "strict_macro_precision": sum(row["precision"] for row in per_label.values()) / count,
        "strict_macro_recall": sum(row["recall"] for row in per_label.values()) / count,
        "strict_micro_f1": _f1(micro_p, micro_r),  # extra; not a course metric
        "per_label": per_label,
        "documents": len(ids),
        "gold_entities": sum(n_gold[label] for label in labels),
        "predicted_entities": sum(n_pred[label] for label in labels),
    }


def format_scores(scores: dict) -> str:
    """A readable table of the per-label and overall scores."""
    lines = [f"{'label':<10} {'F1':>6} {'P':>6} {'R':>6} {'gold':>6} {'pred':>6}"]
    for label, row in scores["per_label"].items():
        lines.append(f"{label:<10} {row['f1']:6.3f} {row['precision']:6.3f} {row['recall']:6.3f} "
                     f"{row['support']:6d} {row['tp'] + row['fp']:6d}")
    lines.append(f"Strict macro-F1 {scores['strict_macro_f1']:.4f} | macro-P {scores['strict_macro_precision']:.4f}"
                 f" | macro-R {scores['strict_macro_recall']:.4f} | micro-F1 {scores['strict_micro_f1']:.4f}"
                 f" | {scores['documents']} documents")
    return "\n".join(lines)
