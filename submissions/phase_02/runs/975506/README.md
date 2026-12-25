# Submission 975506 (Phase 2: Legal Named Entity Recognition)

- **Submission ID:** `975506` (as recorded; awaiting the Codabench screenshot)
- **Recorded date:** 2026-10-10 19:30
- **Portal score:** **0.1386** (strict macro-F1 on the hidden test set)
- **Status:** Superseded

## Model
Encoder of the Phase 1 V2 encoder-decoder model with rank-8 LoRMA adapters and the character-level tagging head.

## Code
[`Legal_NER_Phase2_V2_LORMA_CharacterBoundary.ipynb`](../../../../notebooks/phase_02_legal_ner/historical_experiments/Legal_NER_Phase2_V2_LORMA_CharacterBoundary.ipynb) (saved without outputs)

## Notes
- Identified by the author's notes of 11 October; the lowest Phase 2 score.
- Not recorded.

Earlier records described the Phase 2 runs as RoBERTa-Legal, InLegalBERT and BERT-base models with a 14-class head, scored by strict micro-F1. No notebook in the repository uses any of those models, the course requires every model to start from one of the four Phase 1 models, and Phase 2 is scored by strict macro-F1 over 12 labels.
