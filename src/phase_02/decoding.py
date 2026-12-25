"""From model scores to entity spans.

1. Windows to documents. A character can appear in two overlapping windows.
   Its scores are averaged, each window weighted by how far the character is
   from that window's edge (1.0 at the edge, up to 2.0 at 64 or more
   characters in), so the window with more context counts more. Characters
   no window covers (only leading or trailing spaces) are set to O.
2. Scores to tags: the best-scoring tag for each character.
3. Tags to spans: a span starts at a B- tag, or at an I- tag that doesn't
   continue the previous character's entity, and runs while the following
   characters carry I- tags of the same label. Offsets are used as they are.
4. Calibration (optional): subtract a per-label bias from that label's B-
   and I- scores, so a label the model over-predicts needs more confidence.
   The biases are chosen on the validation documents in one pass over the
   labels: for each label, try -1, -0.5, 0, 0.5, 1, 1.5, 2 and 3 with the
   earlier labels' choices fixed, and keep a change only if it raises
   validation strict macro-F1 (ties keep the smaller bias). The same biases
   are then used on the test documents.

The span decoder is vectorised with NumPy; tests/test_phase_02.py checks it
against the notebook's character-by-character loop.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from src.phase_02.boundary_model import MODEL_INPUTS, autocast_context
from src.phase_02.data import LABELS, Span
from src.phase_02.metrics import strict_span_scores
from src.phase_02.windows import collate_windows

CALIBRATION_CANDIDATES = (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
UNCOVERED_SCORE = -5.0  # every entity tag of a character no window covers (O gets 0)


@lru_cache(maxsize=8)
def _tag_tables(tag_names: Tuple[str, ...]):
    """For each tag id: its label index (-1 for O) and whether it is an I- tag."""
    names: List[str] = []  # labels in the order their tags first appear
    for tag in tag_names:
        if tag != "O" and tag[2:] not in names:
            names.append(tag[2:])
    index = {label: i for i, label in enumerate(names)}
    label_of = np.array([-1 if tag == "O" else index[tag[2:]] for tag in tag_names], dtype=np.int64)
    inside = np.array([tag.startswith("I-") for tag in tag_names], dtype=bool)
    return label_of, inside, names


def spans_from_tags(tag_ids, tag_names: Sequence[str]) -> List[Span]:
    """Turn one tag id per character into (start, end, label) spans."""
    tag_ids = np.asarray(tag_ids, dtype=np.int64)
    if tag_ids.size == 0:
        return []
    label_of, inside, names = _tag_tables(tuple(tag_names))
    label = label_of[tag_ids]
    # continues[p]: character p extends the entity running at p - 1
    continues = np.zeros(tag_ids.size, dtype=bool)
    continues[1:] = inside[tag_ids[1:]] & (label[1:] == label[:-1])
    starts = np.flatnonzero((label >= 0) & ~continues)
    stops = np.append(np.flatnonzero(~continues), tag_ids.size)  # where a running entity must end
    ends = stops[np.searchsorted(stops, starts, side="right")]
    return [(int(s), int(e), names[label[s]]) for s, e in zip(starts, ends)]


@torch.no_grad()
def document_scores(model, windows: Sequence[dict], doc_lengths: Dict[str, int], device,
                    batch_size: int = 4, pad_token_id: int = 0, num_tags: int = 2 * len(LABELS) + 1,
                    criterion=None, amp_dtype: Optional[torch.dtype] = None):
    """Run the model over the windows (in order) and blend them into one
    [characters, tags] score array per document. Also returns the mean loss
    when a criterion is given (windows then need targets), else None."""
    model.eval()
    sums: Dict[str, np.ndarray] = {}
    weights: Dict[str, np.ndarray] = {}
    loss_total, loss_batches = 0.0, 0
    for first in range(0, len(windows), batch_size):
        batch = collate_windows(list(windows[first:first + batch_size]), pad_token_id)
        inputs = {name: batch[name].to(device, non_blocking=True) for name in MODEL_INPUTS}
        with autocast_context(device, amp_dtype):
            logits = model(**inputs)
        logits = logits.float()
        if criterion is not None:
            loss = criterion(logits.reshape(-1, num_tags), batch["char_labels"].to(device).reshape(-1))
            if torch.isfinite(loss):
                loss_total += float(loss)
                loss_batches += 1
        logits = logits.cpu().numpy()
        for row, doc_id in enumerate(batch["document_ids"]):
            start, length = batch["char_starts"][row], batch["char_lengths"][row]
            if not 0 <= start < start + length <= doc_lengths[doc_id]:
                raise ValueError(f"Window [{start}, {start + length}) is outside document {doc_id}")
            if doc_id not in sums:
                sums[doc_id] = np.zeros((doc_lengths[doc_id], num_tags), dtype=np.float32)
                weights[doc_id] = np.zeros(doc_lengths[doc_id], dtype=np.float32)
            positions = np.arange(length)
            edge_distance = np.minimum(positions, length - 1 - positions)
            weight = 1.0 + np.minimum(edge_distance, 64).astype(np.float32) / 64.0
            sums[doc_id][start:start + length] += logits[row, :length] * weight[:, None]
            weights[doc_id][start:start + length] += weight
    scores = {}
    for doc_id, length in doc_lengths.items():
        blended = np.full((length, num_tags), UNCOVERED_SCORE, dtype=np.float32)
        blended[:, 0] = 0.0  # tag 0 is O
        if doc_id in sums:
            covered = weights[doc_id] > 0
            blended[covered] = sums[doc_id][covered] / weights[doc_id][covered, None]
        scores[doc_id] = blended
    mean_loss = loss_total / max(loss_batches, 1) if criterion is not None else None
    return scores, mean_loss


def bias_vector(biases: Optional[Dict[str, float]], tag_names: Sequence[str]) -> Optional[np.ndarray]:
    """The amount to subtract from each tag's score (the label's bias on its B- and I- tags)."""
    if not biases:
        return None
    return np.array([0.0 if tag == "O" else float(biases.get(tag[2:], 0.0)) for tag in tag_names], dtype=np.float32)


def decode_documents(scores_by_doc: Dict[str, np.ndarray], tag_names: Sequence[str],
                     biases: Optional[Dict[str, float]] = None) -> Dict[str, List[Span]]:
    """Spans for every document, after subtracting the label biases (if any)."""
    shift = bias_vector(biases, tag_names)
    decoded = {}
    for doc_id, scores in scores_by_doc.items():
        tags = (scores if shift is None else scores - shift).argmax(axis=-1)
        decoded[doc_id] = spans_from_tags(tags, tag_names)
    return decoded


def calibrate_biases(scores_by_doc: Dict[str, np.ndarray], gold: Dict[str, List[Span]], tag_names: Sequence[str],
                     labels: Sequence[str] = LABELS, candidates: Sequence[float] = CALIBRATION_CANDIDATES,
                     log=print):
    """Choose one bias per label on held-out documents (see the module docstring).
    Returns (biases, scores without biases, scores with the chosen biases)."""
    doc_ids = list(scores_by_doc)

    def evaluate(biases):
        """Strict span scores on these documents with the given per-label offsets."""
        return strict_span_scores(gold, decode_documents(scores_by_doc, tag_names, biases), labels, doc_ids)

    biases = {label: 0.0 for label in labels}
    raw = evaluate(biases)
    best = raw["strict_macro_f1"]
    for label in labels:
        best_bias, best_score = biases[label], best
        for candidate in candidates:
            trial = evaluate({**biases, label: float(candidate)})["strict_macro_f1"]
            if trial > best_score + 1e-8 or (abs(trial - best_score) <= 1e-8 and abs(candidate) < abs(best_bias)):
                best_bias, best_score = float(candidate), trial
        biases[label], best = best_bias, best_score
        log(f"  {label:<10} bias {best_bias:+.1f} -> validation strict macro-F1 {best:.4f}")
    return biases, raw, evaluate(biases)
