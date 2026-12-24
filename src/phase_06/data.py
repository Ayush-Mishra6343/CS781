"""Phase 6 data: judgments with reference summaries (train) or without (test).

Each record is {"id", "document", "summary"}; test records have no summary.
"""

import hashlib
import json
import random


def load_records(path):
    """Read a course JSON file (a list of {id, document[, summary]}); ids become strings."""
    with open(path, encoding="utf-8") as f:
        records = json.load(f)
    for r in records:
        r["id"] = str(r["id"])
    return records


def split_train_val(records, val_ratio=0.10, seed=42):
    """The submitted run's split: drop blank summaries, then hold out 10% of the judgments.

    Records with the same judgment text stay on the same side, so no judgment is in both
    halves. The order (shuffled by seed 42) matches the original, so "the first 50
    validation judgments" means the same documents here as there.
    """
    groups = {}
    for r in records:
        if str(r.get("summary", "")).strip():
            key = hashlib.sha256(r["document"].strip().encode("utf-8")).hexdigest()
            groups.setdefault(key, []).append(r)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    n_val = max(1, int(len(keys) * val_ratio))
    held_out = set(keys[:n_val])
    train = [r for k in keys if k not in held_out for r in groups[k]]
    val = [r for k in keys if k in held_out for r in groups[k]]
    return train, val
