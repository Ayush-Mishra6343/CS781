"""Stage 2 prompt: the packed judgment, then the evidence block, then "FINAL HEADNOTE:".

V1 is a plain language model, so it simply continues this text; what it writes after
"FINAL HEADNOTE:" is the summary. The prompt is kept within 720 tokens so that V1 has
room for 260 more within its 1,024-token window.
"""

HEADER = "TASK:\nGenerate a concise, accurate and legally faithful Indian Supreme Court headnote.\n\nSOURCE JUDGMENT:\n"
MIDDLE = "\n\nSTRUCTURED LEGAL EVIDENCE:\n"
FOOTER = "\n\nFINAL HEADNOTE:\n"


def build_prompt(judgment_text, evidence_text, tokenizer, max_prompt_tokens=720):
    """The stage-2 prompt: the task line, the judgment and the evidence, each cut to its share of
    max_prompt_tokens (the evidence gets 28% of the room, at most 180 tokens), then 'FINAL HEADNOTE:'.
    """
    overhead = len(tokenizer.encode(HEADER + MIDDLE + FOOTER, add_bos=False, add_eos=False))
    budget = max_prompt_tokens - overhead
    evidence_budget = min(180, int(budget * 0.28))  # the evidence gets at most 180 tokens
    judgment_budget = budget - evidence_budget
    evidence = tokenizer.decode(tokenizer.encode(evidence_text, add_bos=False, add_eos=False)[:evidence_budget]).strip()
    judgment = tokenizer.decode(tokenizer.encode(judgment_text, add_bos=False, add_eos=False)[:judgment_budget]).strip()
    return f"{HEADER}{judgment}{MIDDLE}{evidence}{FOOTER}"
