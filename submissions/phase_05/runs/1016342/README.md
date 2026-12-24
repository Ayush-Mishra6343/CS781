# Submission 1016342 (Phase 5: Legal Statute Identification)

- **Submission ID:** `1016342` (as recorded; awaiting the Codabench screenshot)
- **Recorded date:** 2026-10-28 20:53
- **Portal score:** **0.3700** (macro-F1 on the hidden test set)
- **Status:** Selected

## Model
Ensemble of earlier Phase 5 models (members and combining script not kept).

## Code
Not in the repository. The main notebook (`00_BEST_OFFICIAL_IMPLEMENTATION.ipynb`) writes a file with this name, but it was saved without outputs and, when its cached data and checkpoint are missing, it copies the archived predictions instead of making them.

## Notes
- Highest recorded Phase 5 score. The prediction file is archived, but it cannot be rebuilt: the member predictions and the script that combined them were not kept.
- Earlier records described this as a step-zero SwiGLU-LoRMA model with a BM25/TF-IDF reranker and an InLegalBERT member; no notebook or saved output supports that.

## What is archived
`submissions/phase_05/best_official/prediction.json`: 13,019 test cases, 4.93 statutes per case on average, none empty. The single model the repository can train and run is described in `configs/phase_05/config.json` (`reproducible_model`, dev macro-F1 0.2212).

Model descriptions follow the author's notes from 28 October 2026. Earlier records described the Phase 5 runs as BM25, TF-IDF, DeBERTa-v3 and Legal-BERT models, and the winner as a step-zero SwiGLU-LoRMA model with a BM25/TF-IDF reranker and an InLegalBERT member. No notebook or file in the repository contains any of those models, and the course requires every model to start from one of the four Phase 1 models.
