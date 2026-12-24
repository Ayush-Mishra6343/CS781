"""Phase 2 data: the 12 entity labels and the official data files.

The task (course document, section 8): find every legal entity in a court
judgment and give its exact character span and label. A predicted entity is
correct only if its start offset, end offset and label all match the
reference exactly; one character off counts as wrong.

Files (Hugging Face dataset Exploration-Lab/CS-781-Capstone, folder Phase_2_LNER):
    Train/fold1-text.json, Train/fold2-text.json  {doc_id: full judgment text}
    Train/fold1-gold.json, Train/fold2-gold.json  {doc_id: [[start, end, label, text], ...]}
    Train/labels.txt                              the 12 labels
    Test/fold3-text.json                          {doc_id: text}; its labels are private
Each fold has 35 documents. Offsets are Python string indices, so
text[start:end] is the entity.

This module is plain Python (no PyTorch), so the evaluator can use it anywhere.
"""

from __future__ import annotations

import json
import os
import random
from typing import Dict, Iterable, List, Sequence, Tuple

# The 12 labels, in the order of labels.txt and the course document.
LABELS: Tuple[str, ...] = (
    "APP", "RESP", "A.COUNSEL", "R.COUNSEL", "JUDGE", "WIT",
    "AUTH", "COURT", "STAT", "PREC", "DATE", "CASENO",
)

DATA_FILES = ("fold1-text.json", "fold1-gold.json", "fold2-text.json",
              "fold2-gold.json", "fold3-text.json", "labels.txt")

Span = Tuple[int, int, str]  # (start, end, label)


def find_data_files(data_dir: str, names: Iterable[str] = DATA_FILES) -> Dict[str, str]:
    """Find each named file anywhere under data_dir (the Hugging Face copy
    keeps them in Train/ and Test/). A name found twice is an error, so the
    wrong fold can't be picked up silently. Missing names are left out."""
    wanted = set(names)
    found: Dict[str, List[str]] = {}
    for root, _dirs, files in os.walk(data_dir):
        for name in files:
            if name in wanted:
                found.setdefault(name, []).append(os.path.join(root, name))
    duplicates = {name: paths for name, paths in found.items() if len(paths) > 1}
    if duplicates:
        raise ValueError(f"Found more than one copy of {sorted(duplicates)} under {data_dir}: {duplicates}")
    return {name: paths[0] for name, paths in found.items()}


def read_labels(path: str) -> List[str]:
    """Read labels.txt and check it names exactly the 12 expected labels.

    A line may hold just the label or the label followed by a description;
    blank lines and lines starting with # are skipped.
    """
    labels: List[str] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            first = line.split()[0]
            if first in LABELS and first not in labels:
                labels.append(first)
    if set(labels) != set(LABELS):
        raise ValueError(f"{path} should name the 12 Phase 2 labels; found {labels}")
    return labels


def _load_object(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)  # Phase 2 files are small (35 documents each)
    if not isinstance(data, dict):
        raise TypeError(f"{path} should hold a JSON object keyed by document id, not {type(data).__name__}")
    return data


def read_texts(path: str) -> Dict[str, str]:
    """Read a {doc_id: text} file (also accepts {doc_id: {"text": ...}})."""
    texts = {}
    for doc_id, value in _load_object(path).items():
        if isinstance(value, dict):
            value = value.get("text")
        if not isinstance(value, str):
            raise TypeError(f"{path}: document {doc_id!r} has no text string")
        texts[str(doc_id)] = value
    return texts


def _first_key(record: dict, keys: Sequence[str]):
    for key in keys:
        if key in record:
            return record[key]
    raise KeyError(f"Entity {record!r} has none of the fields {list(keys)}")


def parse_entity(entity) -> Span:
    """Turn one annotation into (start, end, label).

    Accepts the official [start, end, label] or [start, end, label, text]
    lists, and dictionaries with start/end/label fields.
    """
    if isinstance(entity, dict):
        start = _first_key(entity, ("start", "start_char", "start_offset", "begin"))
        end = _first_key(entity, ("end", "end_char", "end_offset", "stop"))
        label = _first_key(entity, ("label", "entity_label", "type", "entity_type"))
    elif isinstance(entity, (list, tuple)) and len(entity) >= 3:
        start, end, label = entity[:3]
    else:
        raise TypeError(f"Unsupported entity format: {entity!r}")
    return int(start), int(end), str(label)


def read_gold(path: str) -> Dict[str, List[Span]]:
    """Read a {doc_id: [[start, end, label, text], ...]} annotation file."""
    gold = {}
    for doc_id, entities in _load_object(path).items():
        if isinstance(entities, dict):  # {"entities": [...]} or a single entity
            entities = entities.get("entities", [entities])
        gold[str(doc_id)] = [parse_entity(entity) for entity in (entities or [])]
    return gold


def check_spans(texts: Dict[str, str], spans_by_id: Dict[str, List[Span]],
                labels: Sequence[str] = LABELS, what: str = "annotations") -> None:
    """Fail loudly on spans that can't be right: an unknown document or
    label, or offsets outside the text. Nothing is repaired silently."""
    known = set(labels)
    problems = []
    for doc_id, spans in spans_by_id.items():
        if doc_id not in texts:
            problems.append((doc_id, "unknown document"))
            continue
        length = len(texts[doc_id])
        for start, end, label in spans:
            if label not in known:
                problems.append((doc_id, start, end, label, "unknown label"))
            elif not 0 <= start < end <= length:
                problems.append((doc_id, start, end, label, f"outside text of length {length}"))
    if problems:
        raise ValueError(f"{len(problems)} invalid {what}, for example {problems[:5]}")


def load_training_documents(text_paths: Sequence[str], gold_paths: Sequence[str]):
    """Merge the training folds into one {id: text} and one {id: spans} map.

    Checks that each fold's text and gold ids match, that folds share no
    document, and that every span is valid. Keeps file order (fold 1 first),
    which the validation split depends on.
    """
    texts: Dict[str, str] = {}
    gold: Dict[str, List[Span]] = {}
    for text_path, gold_path in zip(text_paths, gold_paths):
        fold_texts, fold_gold = read_texts(text_path), read_gold(gold_path)
        if set(fold_texts) != set(fold_gold):
            raise ValueError(f"{text_path} and {gold_path} cover different document ids")
        overlap = set(texts) & set(fold_texts)
        if overlap:
            raise ValueError(f"Documents appear in two folds: {sorted(overlap)[:5]}")
        texts.update(fold_texts)
        gold.update({doc_id: fold_gold[doc_id] for doc_id in fold_texts})
    check_spans(texts, gold)
    return texts, gold


def split_documents(doc_ids: Sequence[str], seed: int = 42, validation_fraction: float = 0.10):
    """Hold out whole documents for validation, exactly as the notebook did:
    shuffle the ids (fold 1 then fold 2, in file order) with
    random.Random(42) and take the first 10% (7 of 70). Returns (train, validation)."""
    ids = list(doc_ids)
    if len(ids) < 2:
        raise ValueError("Need at least two labelled documents to hold one out")
    random.Random(seed).shuffle(ids)
    n_val = min(max(1, int(round(len(ids) * validation_fraction))), len(ids) - 1)
    return ids[n_val:], ids[:n_val]


def write_predictions(predictions: Dict[str, List[Span]], path: str) -> None:
    """Write prediction.json in the official format {doc_id: [[start, end, label], ...]}."""
    serialisable = {str(doc_id): [[int(s), int(e), str(label)] for s, e, label in spans]
                    for doc_id, spans in predictions.items()}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(serialisable, handle, ensure_ascii=False)
