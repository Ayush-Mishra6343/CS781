# Submission 974378 (Phase 2: Legal Named Entity Recognition)

- **Submission ID:** `974378` (as recorded; awaiting the Codabench screenshot)
- **Recorded date:** 2026-10-10 14:02
- **Portal score:** **0.1874** (strict macro-F1 on the hidden test set)
- **Status:** Superseded

## Model
Not identified. Earlier records called this a pilot RoBERTa token classifier, which no notebook or saved output supports.

## Code
Not identified: nothing in the repository links a notebook to this score. One candidate is the token-level branch of the main notebook (`00_BEST_OFFICIAL_IMPLEMENTATION.ipynb`, one BIO tag per token, 3 epochs), whose run folder survives on the author's drive with validation strict macro-F1 0.1623.

## Notes
- Superseded by later runs.

Earlier records described the Phase 2 runs as RoBERTa-Legal, InLegalBERT and BERT-base models with a 14-class head, scored by strict micro-F1. No notebook in the repository uses any of those models, the course requires every model to start from one of the four Phase 1 models, and Phase 2 is scored by strict macro-F1 over 12 labels.
