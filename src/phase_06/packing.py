"""Fit a long judgment into a token budget: keep its opening and its ending.

Judgments run to thousands of words (median about 3,200), but the models see only
about 500 tokens. The opening states the facts and the question; the ending holds the
decision. `pack_lead_tail` keeps whole sentences from the start (two thirds of the
budget) and from the end (the rest), joined by a "[...]" marker.
"""

import re

SEPARATOR = "\n[...]\n"


def split_sentences(text):
    """Split at . ! or ? followed by a space and a capital letter, digit, quote or bracket."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    parts = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9"\'\(\[])', text)
    sentences = [s.strip() for s in parts if s.strip()]
    return sentences or [text]


def pack_lead_tail(text, tokenizer, max_tokens=640, lead_ratio=0.67, separator=SEPARATOR):
    """Fit a long text into max_tokens: whole sentences from the start (lead_ratio of the budget) and from the end,
    joined by a [...] line. A text that already fits comes back unchanged.
    """
    sentences = split_sentences(text)
    if not sentences:
        return ""
    if len(tokenizer.encode(text)) <= max_tokens:
        return text  # it already fits
    available = max(1, max_tokens - len(tokenizer.encode(separator)))
    lead_budget = int(available * lead_ratio)
    tail_budget = available - lead_budget

    # Opening: whole sentences while they fit (a first sentence that is too long is cut).
    lead, used, n_lead = [], set(), 0
    for i, s in enumerate(sentences):
        n = len(tokenizer.encode(s))
        if n_lead + n <= lead_budget:
            lead.append(s)
            n_lead += n
            used.add(i)
        else:
            if not lead:
                lead.append(tokenizer.decode(tokenizer.encode(s)[:lead_budget]))
                used.add(i)
            break

    # Ending: whole sentences backwards from the end, never reusing an opening sentence.
    tail, n_tail = [], 0
    for i in range(len(sentences) - 1, -1, -1):
        if i in used:
            break
        n = len(tokenizer.encode(sentences[i]))
        if n_tail + n <= tail_budget:
            tail.insert(0, sentences[i])
            n_tail += n
            used.add(i)
        else:
            if not tail and tail_budget > 10:
                tail.insert(0, tokenizer.decode(tokenizer.encode(sentences[i])[-tail_budget:]))
            break

    lead_text, tail_text = " ".join(lead).strip(), " ".join(tail).strip()
    return f"{lead_text}{separator}{tail_text}" if tail_text else lead_text
