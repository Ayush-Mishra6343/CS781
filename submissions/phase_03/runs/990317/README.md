# Submission 990317 (Phase 3: Rhetorical Role Prediction)

- **Submission ID:** `990317` (as recorded; awaiting the Codabench screenshot)
- **Recorded date:** 2026-10-15 11:20
- **Portal score:** **0.4292** (macro-F1 over the 13 roles on the hidden test set)
- **Status:** Superseded

## Model
Majority vote of the three V1 taggers (context, continued, cross-validated), sentence by sentence; when all three disagree, the context tagger's role is kept.

## Code
[`Phase3_RR_V1_Three_Model_Ensemble_v8.ipynb`](../../../../notebooks/phase_03_rhetorical_role_classification/historical_experiments/Phase3_RR_V1_Three_Model_Ensemble_v8.ipynb) (saved without outputs); `scripts/phase_03/infer.py` with the three taggers' checkpoints rebuilds it.

## Notes
- Most likely this vote: the author's notes list the leaderboard scores of the V1 taggers and the vote as 0.4311, 0.4292, 0.4278 and 0.3941, and 0.4292 is the only one not tied to a single tagger; the submission IDs follow the notebook versions. The recorded date is earlier than the vote's files (the evening of 15 October), so this match is not certain.
- Scored below its best member (0.4311): two of its three members are weaker on the leaderboard, and a vote of labels can't weigh how sure each tagger is.

## What is archived
`submissions/phase_03/best_official/prediction.json` (10 test judgments, 2,197 roles) is this vote: it equals the vote of the three taggers' saved test predictions, and compressed as the notebook does it, it has exactly the recorded size of the submitted zip (1,557 bytes). `submissions/phase_03/README.md` explains the checks.

Earlier records described the Phase 3 runs as Legal-RoBERTa, InLegalBERT and Longformer models, LoRA/LoRMA/BitFit ensembles with asymmetric or BCE losses, and a 7-role task. No Phase 3 notebook uses any of those models, losses or ensembles; every one starts from the author's own Phase 1 models (V1, V2, V3 or the hybrid), as the course requires, and the task has 13 roles.
