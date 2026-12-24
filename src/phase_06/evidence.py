"""Stage 1: turn V2's draft summary of a judgment into a labelled "evidence" block.

V2 (with its trained adapters) writes a draft summary from the packed judgment. The
block below files pieces of that draft under nine headings. Most of it is fixed text or
simple pattern matching: the disposition comes from phrases such as "appeal allowed",
the citations are section, article and law-report patterns, and four headings
(legal issues, procedural history, limitations, and reasoning when the draft has no
third numbered point) are the same sentence for every judgment. The wording is kept
exactly as submitted, because the V1 prompt in stage 2 depends on it.
"""

import re

from src.phase_06.generation import v2_generate
from src.phase_06.packing import pack_lead_tail


def extract_disposition(text):
    """Name the outcome from phrases such as 'appeal allowed' or 'remanded'; a fixed default otherwise."""
    t = text.lower()
    if re.search(r"\bappeal\s+(is\s+)?allowed\b|\ballowing\s+the\s+appeal\b|\bconviction\s+set\s+aside\b", t):
        return "Appeal allowed; impugned judgment set aside."
    if re.search(r"\bappeal\s+(is\s+)?dismissed\b|\bdismissing\s+the\s+appeal\b", t):
        return "Appeal dismissed; impugned order confirmed."
    if re.search(r"\bpetition\s+(is\s+)?allowed\b", t):
        return "Writ petition allowed."
    if re.search(r"\bpetition\s+(is\s+)?dismissed\b", t):
        return "Petition dismissed."
    if "remanded" in t or "remit" in t:
        return "Matter remanded to lower court for fresh disposal."
    return "Appeal disposed of with directions."


def extract_citations(text):
    """Up to six distinct mentions of sections, articles and bracketed law-report references."""
    found = re.findall(r"\b[Ss]ection\s+\d+[\(\)\w]*", text)
    found += re.findall(r"\b[Aa]rticle\s+\d+[\(\)\w]*", text)
    found += re.findall(r"\[\d+[^\]]*\]", text)
    return list(dict.fromkeys(found))[:6]


def format_evidence(v2_text, judgment_text=""):
    """File V2's draft under the nine headings, in the exact layout the submitted prompts used."""
    disposition = extract_disposition(v2_text + " " + judgment_text[-500:])
    # The part after "HELD:" holds the decision; the part before it, the facts.
    held = re.search(r"(?:HELD|\^ HELD|held\s*:)\s*:(.*)", v2_text, re.IGNORECASE | re.DOTALL)
    if held:
        holding, facts = held.group(1).strip(), v2_text[:held.start()].strip()
    else:
        holding, facts = v2_text, ""
    points = [p.strip() for p in re.split(r"\b\d+\.\s+", holding) if len(p.strip()) > 15]
    principal = points[0] if points else holding[:180]
    ratio = points[1] if len(points) > 1 else principal
    reasoning = points[2] if len(points) > 2 else "Court interpreted applicable statutory scope based on legislative intent."
    citations = extract_citations(v2_text + " " + judgment_text[:1000])
    citations = ", ".join(citations) if citations else "Applicable statutory provisions and judicial precedents."
    essential_facts = facts[:160] if facts else v2_text[:140]
    procedural = "Originating from High Court impugned order; brought on appeal by special leave."
    block = f"""DISPOSITION:
{disposition}

LEGAL ISSUES:
Whether the impugned judgment and interpretation of applicable statutory provisions can be sustained in law.

PRINCIPAL HOLDINGS:
{principal}

RATIO DECIDENDI:
{ratio}

COURT REASONING:
{reasoning}

STATUTES AND CITATIONS:
{citations}

ESSENTIAL FACTS:
{essential_facts}

PROCEDURAL HISTORY:
{procedural}

LIMITATIONS:
Confined to the evidentiary record and specific facts of the present appeal."""
    return block.strip()


def extract_evidence(model, tokenizer, judgment, max_input_tokens=512, lead_ratio=0.67, max_new_tokens=220):
    """Pack the judgment, let V2 write a draft (greedy, penalty 1.15), and format it."""
    packed = pack_lead_tail(judgment, tokenizer, max_tokens=max_input_tokens, lead_ratio=lead_ratio)
    tokens = tokenizer.encode(packed, add_bos=True, add_eos=False)[:max_input_tokens]
    draft = v2_generate(model, tokens, tokenizer, max_new_tokens=max_new_tokens, repetition_penalty=1.15,
                        no_repeat_ngram_size=3)
    return format_evidence(draft, judgment)
