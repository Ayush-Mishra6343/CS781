# Submission 1011971 (Phase 5: Legal Statute Identification)

- **Submission ID:** `1011971` (as recorded; awaiting the Codabench screenshot)
- **Recorded date:** 2026-10-27 14:10
- **Portal score:** **0.2356** (macro-F1 on the hidden test set)
- **Status:** Superseded

## Model
V4 hybrid: the Phase 1 hybrid model (V4) with one cross-attention query per statute.

## Code
[`V4_KAGGLE_HYBRID_LSI.ipynb`](../../../../notebooks/phase_05_statute_identification/historical_experiments/V4_KAGGLE_HYBRID_LSI.ipynb) (saved without outputs)

## Notes
- Superseded by the V3 AdaLoRA model (1012531).
- Predicted 10.50 statutes per test case on average, against 3.70 per training case, so precision was low.

Model descriptions follow the author's notes from 28 October 2026. Earlier records described the Phase 5 runs as BM25, TF-IDF, DeBERTa-v3 and Legal-BERT models, and the winner as a step-zero SwiGLU-LoRMA model with a BM25/TF-IDF reranker and an InLegalBERT member. No notebook or file in the repository contains any of those models, and the course requires every model to start from one of the four Phase 1 models.
