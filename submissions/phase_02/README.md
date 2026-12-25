# Phase 2: Legal Named Entity Recognition: Submissions Archive

**Task:** mark every legal entity in an Indian court judgment with its exact character span and one of 12 labels: appellant (APP), respondent (RESP), their counsel (A.COUNSEL, R.COUNSEL), judge, witness (WIT), authority (AUTH), court, statute (STAT), precedent (PREC), date and case number (CASENO). **Metric:** strict macro-F1. A predicted span counts only if its start, end and label all match a gold span, and F1 is averaged over the 12 labels, so rare labels count as much as common ones.

- **Best recorded score:** **0.3223**, submission `974876` (as recorded; awaiting the Codabench screenshot)
- **What the repository can rerun:** the same model, in `scripts/phase_02/` (the trained weights were not kept)

## Submissions

| Submission ID | Recorded date | Score | Status | Model | Note |
|:---:|:---:|:---:|:---:|:---|:---|
| [`974378`](runs/974378/) | 2026-10-10 14:02 | 0.1874 | Superseded | Not identified | |
| [`974839`](runs/974839/) | 2026-10-10 16:12 | 0.3142 | Superseded | Not identified | |
| [`974860`](runs/974860/) | 2026-10-10 18:45 | 0.3200 | Superseded | Not identified | |
| [`975506`](runs/975506/) | 2026-10-10 19:30 | 0.1386 | Superseded | V2 encoder + LoRMA adapters, character head | |
| [`974876`](runs/974876/) | 2026-10-10 20:18 | **0.3223** | Selected | V1, fully fine-tuned, character head | Rerun by `scripts/phase_02/` |
| [`975538`](runs/975538/) | 2026-10-10 21:05 | 0.3131 | Superseded | Not identified | |
| [`975680`](runs/975680/) | 2026-10-10 22:10 | 0.2931 | Superseded | V1 character model, recovery-control rerun | Validation 0.2755 after calibration |
| [`976720`](runs/976720/) | 2026-10-10 23:50 | 0.3092 | Superseded | Five V1 token-level models, one per fold | Out-of-fold 0.2648 |
| [`976925`](runs/976925/) | 2026-10-11 02:15 | 0.2367 | Superseded | Not identified | |

IDs, dates and scores are as recorded and await the Codabench screenshots. The 0.3223 file is matched to its code by the checks below; the 0.3092, 0.2931 and 0.1386 runs by the author's notes of 11 October 2026. The other five are not identified.

## How the selected file is matched to its code

- `best_official/prediction.json` is the submitted file: compressed as the notebook does it, it has exactly the recorded size of the submitted `submission.zip` (28,771 bytes).
- It came from the main notebook's character-level branch, not its token-level branch. The token-level branch's own run survives on the author's drive, and its file looks different: documents in sorted order, 7,178 spans of which 953 pairs overlap (each window is decoded on its own), and the same spans as the archived file in only 1 of 35 documents. The archived file keeps the test file's document order, as the character-level runs do, and has no overlapping spans, which blending all windows into one score per character guarantees.
- A later notebook (`Legal_NER_Phase2_V1_BestBranch_ValidationSelected.ipynb`) says the 0.3223 file came from the token-level branch; the checks above show it did not.

## What the scores show

- Tagging characters instead of tokens worked best. An entity edge often falls inside a BPE token, so one tag per token can't mark it exactly. The token-level branch of the same notebook reached 0.1623 strict macro-F1 on the 7 validation judgments, and the best token-level submission, a five-fold ensemble, scored 0.3092.
- 399 of the 3,853 submitted spans (10%) are a single character, which almost never matches a gold entity. The later rescue notebooks add a minimum span length.
- The Phase 1 V2 encoder with LoRMA adapters scored lowest (0.1386).

## Correction

Earlier records described the Phase 2 runs as RoBERTa-Legal, InLegalBERT and BERT-base models with a 14-class head, scored by strict micro-F1. No notebook in the repository uses any of those models, the course requires every model to start from one of the four Phase 1 models, and Phase 2 is scored by strict macro-F1 over 12 labels.
