# Phase 5 archive: submission 1016342

- **Recorded score:** **0.3700** macro-F1 on the hidden test set (as recorded; awaiting the Codabench screenshot)
- **Recorded date:** 2026-10-28 20:53

## What is here

| File | What it is |
|:---|:---|
| `prediction.json` | The submitted predictions: 13,019 test cases, 4.93 statutes per case on average, none empty |
| `phase_5_ensemble.zip`, `submission.zip` | The submitted zip (one file under two names, stored with Git LFS) |
| `config.json` | The submission record, corrected |
| `CS781_Phase5_LSI_V1_SwiGLU_LoRMA.ipynb` | The V1 baseline notebook, saved without outputs. It did not make this submission |
| `V4_KAGGLE_HYBRID_LSI.ipynb` | Despite its name, a second copy of the V1 notebook above. The V4 notebook is in `notebooks/phase_05_statute_identification/historical_experiments/` |
| `model.py` | A small classifier sketch, the same as `src/phase_05/model.py`; not a trained model |

The predictions come from an ensemble whose member predictions and combining script were not kept, so they can't be rebuilt. The model the repository can train, run and score is in `scripts/phase_05/` (dev macro-F1 0.2212 in the original run).
