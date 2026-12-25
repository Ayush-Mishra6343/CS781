# Phase 2: Legal Named Entity Recognition (L-NER)

- **Task:** mark legal entities in a judgment with exact character spans and one of 12 labels
- **Metric:** strict macro-F1 (start, end and label must all match)
- **Best recorded score:** **0.3223** (as recorded; awaiting the Codabench screenshot)
- **Model:** the Phase 1 V1 model, fully fine-tuned, with a small head that tags every character; one score bias per label tuned on validation

## Where things are

- Train, predict and score: [`scripts/phase_02/`](../../scripts/phase_02/)
- Model and data code: [`src/phase_02/`](../../src/phase_02/) (`boundary_model.py`, `windows.py`, `decoding.py`, `metrics.py`, `data.py`)
- All submissions: [`submissions/phase_02/`](../../submissions/phase_02/)
- Notebooks: [`notebooks/phase_02_legal_ner/`](../../notebooks/phase_02_legal_ner/)
