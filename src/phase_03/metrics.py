"""Phase 3 scores: macro precision, recall and F1 over all 13 roles.

Every role counts, including roles that never occur in the gold labels of a
split (their F1 is 0). That is the "fixed-13" score the notebooks reported and
used to pick models; the course names Macro-F1 as the primary metric and macro
precision and recall as secondary ones. The notebooks scored each domain on its
own and averaged CL and IT, so both domains weigh the same; scores() reports
that average and also the score over all sentences pooled.
"""

import numpy as np


def macro_scores(gold, pred, n_labels):
    """Macro precision, recall and F1 over n_labels roles, with per-role detail."""
    gold, pred = np.asarray(gold, dtype=np.int64), np.asarray(pred, dtype=np.int64)
    if gold.shape != pred.shape:
        raise ValueError(f"{gold.size} gold labels but {pred.size} predictions")
    confusion = np.zeros((n_labels, n_labels), dtype=np.int64)
    np.add.at(confusion, (gold, pred), 1)
    tp = np.diag(confusion).astype(float)
    support = confusion.sum(axis=1).astype(float)    # how often each role is the gold label
    predicted = confusion.sum(axis=0).astype(float)  # how often each role is predicted
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(tp), where=(precision + recall) > 0)
    return {"macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()),
            "macro_f1": float(f1.mean()), "per_role_f1": f1.tolist(), "support": support.astype(int).tolist()}


def scores(gold_by_domain, pred_by_domain, n_labels):
    """Scores per domain, their mean (the notebooks' model-selection score) and pooled.

    Both arguments map a domain to a flat list of role indices, sentences in order.
    """
    out = {domain: macro_scores(gold_by_domain[domain], pred_by_domain[domain], n_labels)
           for domain in gold_by_domain}
    out["mean_domain_macro_f1"] = float(np.mean([out[d]["macro_f1"] for d in gold_by_domain]))
    out["pooled"] = macro_scores([y for d in gold_by_domain for y in gold_by_domain[d]],
                                 [y for d in gold_by_domain for y in pred_by_domain[d]], n_labels)
    return out
