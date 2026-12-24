# Submission 975680 (Phase 2: Legal Named Entity Recognition)

- **Submission ID:** `975680` (as recorded; awaiting the Codabench screenshot)
- **Recorded date:** 2026-10-10 22:10
- **Portal score:** **0.2931** (strict macro-F1 on the hidden test set)
- **Status:** Superseded

## Model
Recovery-control rerun of the character-level model (Phase 1 V1, fully fine-tuned; character head with multi-scale convolutions) with the original split and settings.

## Code
[`Legal_NER_Phase2_V1_Recovery_Control_Single_Submission.ipynb`](../../../../notebooks/phase_02_legal_ner/historical_experiments/Legal_NER_Phase2_V1_Recovery_Control_Single_Submission.ipynb) (saved without outputs)

## Notes
- Identified by the author's notes of 11 October. Its run folder survives on the author's drive: best validation strict macro-F1 0.259 at epoch 4 of 6, 0.2755 after bias calibration.
- Scored below the 0.3223 model it set out to reproduce; its head is not the same (multi-scale convolutions).

Earlier records described the Phase 2 runs as RoBERTa-Legal, InLegalBERT and BERT-base models with a 14-class head, scored by strict micro-F1. No notebook in the repository uses any of those models, the course requires every model to start from one of the four Phase 1 models, and Phase 2 is scored by strict macro-F1 over 12 labels.
