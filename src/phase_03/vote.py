"""Majority vote of several role taggers, sentence by sentence.

The role most models chose wins. A tie goes to the earliest model in the list
that chose one of the tied roles, so with three models that all disagree the
first model's role is kept. The submitted vote listed the context model
first: it had the best leaderboard score of the three on its own.
"""

from collections import Counter


def vote_sentence(roles):
    """The winning role among one sentence's predictions (one per model)."""
    counts = Counter(roles)  # Counter keeps first-seen order, i.e. model order
    top = max(counts.values())
    return next(role for role, n in counts.items() if n == top)


def vote_documents(predictions_by_model):
    """predictions_by_model: one {document id: [role, ...]} per model, all with
    the same documents and lengths. Returns {document id: [role, ...]} in the
    first model's document order."""
    first = predictions_by_model[0]
    for other in predictions_by_model[1:]:
        if set(other) != set(first):
            raise ValueError("the models predicted different sets of documents")
    out = {}
    for doc_id, roles in first.items():
        per_model = [model[doc_id] for model in predictions_by_model]
        if len({len(x) for x in per_model}) != 1:
            raise ValueError(f"{doc_id}: the models predicted different numbers of sentences")
        out[doc_id] = [vote_sentence(sentence_roles) for sentence_roles in zip(*per_model)]
    return out
