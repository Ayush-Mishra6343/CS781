# Phase 3: the archived submission

The files here are kept as they were found. What each one is:

| File | What it is |
|:---|:---|
| `prediction.json` | The submitted predictions: the vote of three V1 taggers, 10 test judgments, 2,197 roles. Most likely submission 990317 (0.4292). |
| `submission.zip` | Git LFS pointer to the zip of `prediction.json` (1,557 bytes), the file uploaded to Codabench. |
| `phase3_rr_v1_three_model_ensemble_v8/` | The vote's run folder: the same `prediction.json` and zip, the predictions by domain, and an audit of how often the taggers agree. |
| `v1_ensemble.zip` | Git LFS pointer to a zip of that run folder (8,174 bytes); not a submission. |
| `Phase3_RR_V1_Balanced_Context_v3_Codabench.ipynb` | The notebook that trained the context tagger, one of the three. |
| `CS781_Phase3_PEFT_LoRA_LoRMA_BitFit.ipynb` | Not Phase 3: the course's Assignment 4 notebook (GPT-2 on IMDb sentiment) under a Phase 3 name. |
| `model.py` | A LoRA layer sketch that imports `transformers`; no submitted model uses it. |
| `config.json` | A record of the archived vote (the same as `configs/phase_03/config.json`). |

## How often the taggers agree (from the audit)

| Domain | Sentences | All three agree | Two agree | All differ | Vote changed the context tagger's role |
|:---:|---:|---:|---:|---:|---:|
| CL | 1,339 | 844 | 469 | 26 | 41 |
| IT | 858 | 581 | 227 | 50 | 76 |

## Rerunning it

`scripts/phase_03/` rebuilds the three taggers and the vote; see `submissions/phase_03/README.md` for the commands and
how the archived file is matched. The highest recorded Phase 3 score, 0.4337 (992721), is not this file, and its model is
not identified.
