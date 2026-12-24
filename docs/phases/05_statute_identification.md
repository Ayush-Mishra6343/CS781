# Phase 5: Legal Statute Identification (LSI)

- **Task:** predict which of 100 statutes a judgment applies (multi-label)
- **Metric:** macro-F1 over the 100 statutes
- **Best recorded score:** **0.3700**, an ensemble whose members and code were not kept (as recorded; awaiting the Codabench screenshot)
- **Rerunnable model:** V1 HLG-SwiGLU-LoRMA, dev macro-F1 0.2212 in the original run (Codabench 0.2244, most likely the same run)

## Where things are

- Train, predict and score: [`scripts/phase_05/`](../../scripts/phase_05/)
- Model and data code: [`src/phase_05/`](../../src/phase_05/) (`models.py`, `windows.py`)
- All submissions: [`submissions/phase_05/`](../../submissions/phase_05/)
- Notebooks (saved without outputs): [`notebooks/phase_05_statute_identification/`](../../notebooks/phase_05_statute_identification/)
