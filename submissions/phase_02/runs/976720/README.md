# Submission 976720 (Phase 2: Legal Named Entity Recognition)

- **Submission ID:** `976720` (as recorded; awaiting the Codabench screenshot)
- **Recorded date:** 2026-10-10 23:50
- **Portal score:** **0.3092** (strict macro-F1 on the hidden test set)
- **Status:** Superseded

## Model
Five Phase 1 V1 models with one BIO tag per token, each fully fine-tuned for 3 epochs on four of five folds of the 70 labelled judgments; their scores are combined for the test set.

## Code
[`Legal_NER_Phase2_V1_5Fold_OOF_Ensemble.ipynb`](../../../../notebooks/phase_02_legal_ner/historical_experiments/Legal_NER_Phase2_V1_5Fold_OOF_Ensemble.ipynb) (saved without outputs)

## Notes
- Identified by the author's notes of 11 October. Out-of-fold strict macro-F1 0.2648 on the 70 labelled judgments; superseded by 974876.
- One tag per token can't end an entity inside a token, and the decoder trimmed punctuation that belongs to entities such as 'Cr.P.C.'.

Earlier records described the Phase 2 runs as RoBERTa-Legal, InLegalBERT and BERT-base models with a 14-class head, scored by strict micro-F1. No notebook in the repository uses any of those models, the course requires every model to start from one of the four Phase 1 models, and Phase 2 is scored by strict macro-F1 over 12 labels.
