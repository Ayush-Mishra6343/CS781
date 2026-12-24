"""Phase 3 data: judgments split into sentences, one rhetorical role per sentence.

The course's Phase_3_RR folder holds (flat, or in Train/ and Test/ folders):
  CL_train.json, CL_dev.json, IT_train.json, IT_dev.json
      a list of {"id": ..., "text": [sentence, ...], "labels": [role, ...]}
  CL_test.json, IT_test.json
      {document id: [sentence, ...]}, no labels
  label_vocab.json
      {role: index} for the 13 official roles
CL is corporate law and IT is information-technology law.
"""

import json
from pathlib import Path

DOMAINS = ("CL", "IT")


def find_file(data_dir, name):
    """data_dir/name, or the same name inside data_dir/Train or data_dir/Test."""
    data_dir = Path(data_dir)
    for candidate in (data_dir / name, data_dir / "Train" / name, data_dir / "Test" / name):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"{name} not found in {data_dir} (or its Train/ and Test/ folders)")


def load_label_vocab(data_dir):
    """{role: index} from label_vocab.json; the indices must be 0..12."""
    with open(find_file(data_dir, "label_vocab.json"), encoding="utf-8") as f:
        label_to_id = {str(k): int(v) for k, v in json.load(f).items()}
    if sorted(label_to_id.values()) != list(range(len(label_to_id))):
        raise ValueError("label_vocab.json: the indices must run 0..n-1 without gaps")
    return label_to_id


def load_split(data_dir, domain, split, label_to_id):
    """The documents of one domain and split, in file order.

    Each document is {"id", "domain", "sentences", "labels"}; labels are role
    indices, or None for the unlabelled test files.
    """
    path = find_file(data_dir, f"{domain}_{split}.json")
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, dict):  # test files: {document id: sentences}
        rows = [{"id": doc_id, "text": sentences} for doc_id, sentences in raw.items()]
    else:
        rows = raw

    docs = []
    for row in rows:
        doc_id = str(row["id"])
        sentences = [str(s) for s in row["text"]]
        if not sentences:
            raise ValueError(f"{path.name}: document {doc_id} has no sentences")
        labels = row.get("labels")
        if labels is not None:
            if len(labels) != len(sentences):
                raise ValueError(f"{path.name}: document {doc_id} has {len(sentences)} sentences "
                                 f"but {len(labels)} labels")
            unknown = sorted(set(labels) - set(label_to_id))
            if unknown:
                raise ValueError(f"{path.name}: document {doc_id} uses unknown roles {unknown}")
            labels = [label_to_id[x] for x in labels]
        docs.append({"id": doc_id, "domain": domain, "sentences": sentences, "labels": labels})

    ids = [d["id"] for d in docs]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path.name}: duplicate document ids")
    return docs


def load_splits(data_dir, split, label_to_id):
    """{"CL": documents, "IT": documents} for one split (train, dev or test)."""
    return {domain: load_split(data_dir, domain, split, label_to_id) for domain in DOMAINS}
