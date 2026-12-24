"""Stage 3: tidy V1's raw text into a complete headnote, then (optionally) the hand edits.

`clean_headnote` is the submitted run's automatic clean-up: drop a dangling heading or
list number at the end, close open square brackets, and end on a full sentence.

`MANUAL_EDITS` are seven fixed text replacements in six headnotes that were applied by hand to the
archived file after the automatic clean-up (they mend brackets and cut broken trailing
citations; record 232 also gains a page number, "23", that the model did not write).
They are listed here so the archived file can be rebuilt exactly and so the edits are
on the record. The scripts apply them only when asked (`--apply_manual_edits`).
"""

import re


def clean_headnote(text):
    """Tidy one generated headnote: drop a heading or list number left hanging at the end, balance the
    brackets, and end on a complete sentence (or add a full stop)."""
    if not text or not isinstance(text, str):
        return ""
    s = text.strip()
    s = re.sub(r"\r\n", "\n", s)
    s = re.sub(r"[ \t]+", " ", s)
    # A heading left hanging at the end ("HELD:", "DISPOSITION:" ...).
    s = re.sub(r"(?:\^?\s*HELD\s*:\s*|\bHELD\s*:\s*|\bHeld\s*:\s*|\bDISPOSITION\s*:\s*|\bRATIO DECIDENDI\s*:\s*)$",
               "", s).strip()
    # A list number left hanging at the end ("3." or "2)"), or a bare number.
    s = re.sub(r"(?:\b\d+\.|\b\d+\))\s*$", "", s).strip()
    s = re.sub(r"\b\d+\s*$", "", s).strip()
    # An opened bracket at the end ("[" or "[57B"), then close any brackets still open.
    s = re.sub(r"\[[A-Za-z0-9\s]*$", "", s).strip()
    if s.count("[") > s.count("]"):
        s += "]" * (s.count("[") - s.count("]"))
    elif s.count("]") > s.count("["):
        s = re.sub(r"^[^\[]*\]", "", s)  # a stray closing bracket near the start
    # A trailing comma, colon, semicolon or dash becomes a full stop.
    s = re.sub(r"[,;:\-–—]\s*$", ".", s).strip()
    # End at the last full sentence if that keeps at least 80% of the text; else add a full stop.
    ends = list(re.finditer(r"[\.!\?](?=\s+|$)", s))
    if ends and ends[-1].end() / len(s) >= 0.80:
        s = s[:ends[-1].end()].strip()
    elif not s.endswith((".", "!", "?")):
        s += "."
    s = re.sub(r"(?:\b\d+\.|\b\d+\))\s*$", "", s).strip()
    if not s.endswith((".", "!", "?")):
        s += "."
    return s


def defects(text):
    """What the submitted run's final check looked for; an empty list means the headnote passes."""
    found = []
    if not re.search(r"[\.!\?]$", text.strip()):
        found.append("no final full stop")
    if re.search(r"(?:HELD:|\b\d+\.|\b\d+\))\s*$", text.strip()):
        found.append("ends with a heading or list number")
    if text.count("[") > text.count("]"):
        found.append("open square bracket")
    if len(text.split()) < 50:
        found.append("fewer than 50 words")
    return found


# (record id, text the model wrote, text in the submitted file), applied with str.replace.
MANUAL_EDITS = [
    ("5994", "[Punjab Civil Services (Classification, Control and Appeal) Rules, 1968 and the Rules framed thereunder.",
     "[Punjab Civil Services (Classification, Control and Appeal) Rules, 1968] and the Rules framed thereunder."),
    ("232", "(4) [1960] 1 L.L.J.", "(4) [1960] 1 L.L.J. 23]."),
    ("2207", " 3. The High court's decision in the case of [Commissioner of Income Tax, Madras v. M/s.", "."),
    ("6728", "[State of Maharashtra v. M/s. [R.K. Garg & Ors.]", "[State of Maharashtra v. M/s. R.K. Garg & Ors.]"),
    ("6728", "ultra vires and inoperative and the High Court.", "ultra vires and inoperative."),
    ("4938", " and the decision of this Court in [Commissioner of Income Tax v. M/s.", "."),
    ("4917", " in [State of U.P. vs.", "."),
]


def apply_manual_edits(predictions):
    """Apply MANUAL_EDITS to {id: headnote}; returns the ids that changed."""
    changed = []
    for rec_id, old, new in MANUAL_EDITS:
        if rec_id in predictions and old in predictions[rec_id]:
            predictions[rec_id] = predictions[rec_id].replace(old, new)
            changed.append(rec_id)
    return sorted(set(changed))
