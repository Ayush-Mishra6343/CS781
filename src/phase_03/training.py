"""Training the Phase 3 tagger on cached sentence vectors.

Every update uses one CL and one IT document, and each document's loss is
averaged over its own sentences, so both domains count equally even though CL
has about 1.7 times as many training sentences. Rare roles get larger weights
in the loss (see class_weights).
"""

import copy

import numpy as np
import torch
import torch.nn.functional as F

from src.phase_03.context_model import collate_documents, predict_documents
from src.phase_03.data import DOMAINS
from src.phase_03.metrics import scores


def class_weights(docs_by_domain, n_labels, power=0.5, cap=3.0):
    """One loss weight per role: rarer roles weigh more.

    Each domain's role shares are averaged, so CL doesn't dominate. A role's
    weight is (mean share / its share) ** power, capped at cap; a role that
    never occurs gets 0. This equals the notebooks' formula.
    """
    shares = []
    for domain in DOMAINS:
        counts = np.zeros(n_labels)
        for doc in docs_by_domain[domain]:
            counts += np.bincount(doc["labels"], minlength=n_labels)
        if counts.sum() == 0:
            raise ValueError(f"no labelled {domain} sentences")
        shares.append(counts / counts.sum())
    reference = np.mean(shares, axis=0)
    present = reference > 0
    weights = np.zeros(n_labels, dtype=np.float32)
    weights[present] = np.minimum((reference[present].mean() / reference[present]) ** power, cap)
    return torch.tensor(weights)


def sampled_pairs(cl_docs, it_docs, seed):
    """One epoch of (CL, IT) document pairs, as the context and continuation
    notebooks drew them: the same number of documents from each domain (the
    smaller count), drawn without replacement, then put in random order."""
    n = min(len(cl_docs), len(it_docs))
    rng = np.random.default_rng(seed)
    cl_index = rng.choice(len(cl_docs), size=n, replace=False)
    it_index = rng.choice(len(it_docs), size=n, replace=False)
    for k in rng.permutation(n):
        yield [cl_docs[int(cl_index[k])], it_docs[int(it_index[k])]]


def shuffled_pairs(cl_docs, it_docs, seed):
    """One epoch of pairs as the refit notebook made them: shuffle each domain
    and pair them off. It needs equal document counts (45 and 45 for train+dev)."""
    if len(cl_docs) != len(it_docs):
        raise ValueError(f"shuffled_pairs needs equal counts; got CL={len(cl_docs)}, IT={len(it_docs)}")
    rng = np.random.default_rng(seed)
    cl_order, it_order = rng.permutation(len(cl_docs)), rng.permutation(len(it_docs))
    for a, b in zip(cl_order, it_order):
        yield [cl_docs[int(a)], it_docs[int(b)]]


def pair_loss(logits, labels, lengths, weights):
    """Weighted cross-entropy of each document, divided by the total weight of its
    sentences, then averaged over the documents of the batch."""
    losses = []
    for i in range(labels.shape[0]):
        n = int(lengths[i])
        y = labels[i, :n]
        per_sentence = F.cross_entropy(logits[i, :n].float(), y, weight=weights, reduction="none")
        losses.append(per_sentence.sum() / weights[y].sum().clamp_min(1e-12))
    return torch.stack(losses).mean()


def evaluate(model, docs_by_domain, device, n_labels):
    """Dev scores of a model (see src/phase_03/metrics.py)."""
    gold, pred = {}, {}
    for domain, docs in docs_by_domain.items():
        gold[domain] = [y for d in docs for y in d["labels"]]
        pred[domain] = [y for p in predict_documents(model, docs, device, batch_size=2) for y in p]
    return scores(gold, pred, n_labels)


def train(model, train_docs, weights, *, epochs, lr, weight_decay, pairs, seed, device, n_labels,
          dev_docs=None, patience=None, start_score=None, log=print):
    """AdamW training with gradient clipping at 1.0.

    With dev_docs, the weights after the epoch with the best mean-domain dev
    macro-F1 are kept, and training stops after `patience` epochs without a
    new best. start_score is the score to beat (the starting model's, when
    continuing from a checkpoint); epoch 0 then stands for "no epoch beat it".
    Without dev_docs, the weights after the last epoch are kept.
    Returns (history, best epoch, best dev scores or None).
    """
    weights = weights.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_score = -1.0 if start_score is None else start_score
    best_state, best_epoch, best_metrics, stale = copy.deepcopy(model.state_dict()), 0, None, 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total, steps = 0.0, 0
        for docs in pairs(train_docs["CL"], train_docs["IT"], seed + epoch):
            features, lengths, labels = collate_documents(docs, device)
            optimizer.zero_grad(set_to_none=True)
            loss = pair_loss(model(features, lengths), labels, lengths, weights)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"epoch {epoch}: the loss is not finite")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach())
            steps += 1
        row = {"epoch": epoch, "mean_pair_loss": total / max(steps, 1)}
        if dev_docs is None:
            best_state, best_epoch = copy.deepcopy(model.state_dict()), epoch
            log(f"epoch {epoch}/{epochs} | loss {row['mean_pair_loss']:.4f}")
            history.append(row)
            continue
        metrics = evaluate(model, dev_docs, device, n_labels)
        row.update({f"dev_{d}_macro_f1": metrics[d]["macro_f1"] for d in dev_docs})
        row["dev_mean_domain_macro_f1"] = metrics["mean_domain_macro_f1"]
        history.append(row)
        log(f"epoch {epoch}/{epochs} | loss {row['mean_pair_loss']:.4f} | "
            + " | ".join(f"{d} {metrics[d]['macro_f1']:.4f}" for d in dev_docs)
            + f" | mean {metrics['mean_domain_macro_f1']:.4f}")
        if metrics["mean_domain_macro_f1"] > best_score:
            best_score, best_epoch, best_metrics, stale = metrics["mean_domain_macro_f1"], epoch, metrics, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if patience is not None and stale >= patience:
                log(f"no better dev score for {patience} epochs; stopping")
                break
    model.load_state_dict(best_state)
    return history, best_epoch, best_metrics
