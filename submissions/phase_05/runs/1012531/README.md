# Submission 1012531 (Phase 5: Legal Statute Identification)

- **Submission ID:** `1012531` (as recorded; awaiting the Codabench screenshot)
- **Recorded date:** 2026-10-27 22:15
- **Portal score:** **0.3097** (macro-F1 on the hidden test set)
- **Status:** Superseded

## Model
V3 AdaLoRA: the Phase 1 V3 model (bidirectional prefix language model) with AdaLoRA adapters and one shared 2-layer head over the 100 statutes.

## Code
[`V3_KAGGLE_ADALORA.ipynb`](../../../../notebooks/phase_05_statute_identification/historical_experiments/V3_KAGGLE_ADALORA.ipynb) (saved without outputs)

## Notes
- Best single model in the author's notes of 28 October; superseded by the ensemble (1016342).
- Predicted 7.29 statutes per test case on average, against 3.70 per training case.

Model descriptions follow the author's notes from 28 October 2026. Earlier records described the Phase 5 runs as BM25, TF-IDF, DeBERTa-v3 and Legal-BERT models, and the winner as a step-zero SwiGLU-LoRMA model with a BM25/TF-IDF reranker and an InLegalBERT member. No notebook or file in the repository contains any of those models, and the course requires every model to start from one of the four Phase 1 models.
