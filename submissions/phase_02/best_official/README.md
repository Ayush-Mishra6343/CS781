# Phase 2 archive: submission 974876

- **Recorded score:** **0.3223** strict macro-F1 on the hidden test set (as recorded; awaiting the Codabench screenshot)
- **Recorded date:** 2026-10-10 20:18

## What is here

| File | What it is |
|:---|:---|
| `prediction.json` | The submitted predictions: 35 test judgments, 3,853 spans. Compressed as the notebook does it, it has exactly the recorded size of `submission.zip` |
| `submission.zip` | The submitted zip (stored with Git LFS) |
| `config.json` | The submission record, corrected |
| `CS781_Phase2_LNER_CharacterBoundary_Calibrated.ipynb` | The notebook with the submitted method, in the character-level cells at the end. Same code as the copy in `notebooks/phase_02_legal_ner/`; only the text cells differ |
| `Legal_NER_Phase2_V1_0p323_Rescue.ipynb` | A later attempt to improve on 0.3223 (minimum span length, all-data refit), saved without outputs. It did not make this submission |
| `model.py`, `character_mapper.py` | Code sketches: an InLegalBERT + BiLSTM tagger and a token-to-character span mapper. Neither made this submission, and the course does not allow InLegalBERT |

The trained weights were not kept. `scripts/phase_02/train.py` retrains the same model, and `scripts/phase_02/infer.py` writes predictions in this format.
