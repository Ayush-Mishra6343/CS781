# Submission 1011978 (Phase 5: Legal Statute Identification)

- **Submission ID:** `1011978` (as recorded; awaiting the Codabench screenshot)
- **Recorded date:** 2026-10-27 16:30
- **Portal score:** **0.2244** (macro-F1 on the hidden test set)
- **Status:** Superseded

## Model
V1 HLG-SwiGLU-LoRMA baseline: the frozen Phase 1 V1 model with SwiGLU-LoRMA adapters, up to 4 windows of 512 tokens, a cross-window Transformer and one query per statute.

## Code
[`CS781_Phase5_LSI_V1_SwiGLU_LoRMA.ipynb`](../../../../notebooks/phase_05_statute_identification/historical_experiments/CS781_Phase5_LSI_V1_SwiGLU_LoRMA.ipynb) (saved without outputs)

## Notes
- First Phase 5 model. scripts/phase_05/train.py reruns this training recipe; the original run reached dev macro-F1 0.2212.
- Predicted about 9 statutes per dev case at the chosen threshold, against 3.92 true ones, so precision was low (dev micro-F1 0.3766).

## Rerunning it
`scripts/phase_05/train.py` reruns this model's training with the original settings (see `configs/phase_05/config.json`). This is most likely the same run: the original run's dev probabilities score 0.2212 with `scripts/phase_05/evaluate.py`.

Model descriptions follow the author's notes from 28 October 2026. Earlier records described the Phase 5 runs as BM25, TF-IDF, DeBERTa-v3 and Legal-BERT models, and the winner as a step-zero SwiGLU-LoRMA model with a BM25/TF-IDF reranker and an InLegalBERT member. No notebook or file in the repository contains any of those models, and the course requires every model to start from one of the four Phase 1 models.
