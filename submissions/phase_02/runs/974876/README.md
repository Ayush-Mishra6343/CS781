# Submission 974876 (Phase 2: Legal Named Entity Recognition)

- **Submission ID:** `974876` (as recorded; awaiting the Codabench screenshot)
- **Recorded date:** 2026-10-10 20:18
- **Portal score:** **0.3223** (strict macro-F1 on the hidden test set)
- **Status:** Selected

## Model
Phase 1 V1 model, fully fine-tuned, with a head that tags every character: each character gets its token's hidden state, its own embedding and its position in the token, then two 1-D convolutions and a classifier over 25 BIO tags. Six epochs with class-weighted focal loss, then one score bias per label tuned on 7 validation judgments.

## Code
[`CS781_Phase2_LNER_CharacterBoundary_Calibrated.ipynb`](../../../../notebooks/phase_02_legal_ner/CS781_Phase2_LNER_CharacterBoundary_Calibrated.ipynb) (the character-level cells at the end)

## Notes
- Highest Phase 2 score. scripts/phase_02/train.py retrains this model with the same settings; the trained weights were not kept.
- 399 of its 3,853 predicted spans (10%) are a single character, which almost never matches a gold entity; later notebooks add a minimum span length.

## What is archived
`artifacts/prediction.json` (the same file as `submissions/phase_02/best_official/prediction.json`): 35 test judgments, 3,853 spans. It is the submitted file: compressed as the notebook does it, it has exactly the recorded size of the submitted zip (28,771 bytes). `submissions/phase_02/README.md` explains how it is matched to the character-level branch of the notebook.

## Rerunning it
`scripts/phase_02/train.py` retrains this model with the notebook's settings (see `configs/phase_02/config.json`).

Earlier records described the Phase 2 runs as RoBERTa-Legal, InLegalBERT and BERT-base models with a 14-class head, scored by strict micro-F1. No notebook in the repository uses any of those models, the course requires every model to start from one of the four Phase 1 models, and Phase 2 is scored by strict macro-F1 over 12 labels.
