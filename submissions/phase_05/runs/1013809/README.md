# Submission 1013809 (Phase 5: Legal Statute Identification)

- **Submission ID:** `1013809` (as recorded; awaiting the Codabench screenshot)
- **Recorded date:** 2026-10-28 09:40
- **Portal score:** **0.2293** (macro-F1 on the hidden test set)
- **Status:** Superseded

## Model
V2 partial fine-tuning: the encoder of the Phase 1 V2 encoder-decoder model.

## Code
[`V2_KAGGLE_PARTIAL_FT.ipynb`](../../../../notebooks/phase_05_statute_identification/historical_experiments/V2_KAGGLE_PARTIAL_FT.ipynb) (saved without outputs)

## Notes
- Superseded by the V3 AdaLoRA model (1012531).
- The adaptation kept only the 4 encoder layers and dropped the 5 decoder layers.

Model descriptions follow the author's notes from 28 October 2026. Earlier records described the Phase 5 runs as BM25, TF-IDF, DeBERTa-v3 and Legal-BERT models, and the winner as a step-zero SwiGLU-LoRMA model with a BM25/TF-IDF reranker and an InLegalBERT member. No notebook or file in the repository contains any of those models, and the course requires every model to start from one of the four Phase 1 models.
