# Submission 988322 (Phase 3: Rhetorical Role Prediction)

- **Submission ID:** `988322` (as recorded; awaiting the Codabench screenshot)
- **Recorded date:** 2026-10-14 20:05
- **Portal score:** **0.4278** (macro-F1 over the 13 roles on the hidden test set)
- **Status:** Superseded

## Model
The context tagger trained further on the training split at a low learning rate (5e-5), kept because dev macro-F1 rose from 0.3671 to 0.4107 after one epoch (the rule: at least +0.01 overall, neither domain down by more than 0.01).

## Code
[`Phase3_RR_V1_Safe_Retrain_v5.ipynb`](../../../../notebooks/phase_03_rhetorical_role_classification/historical_experiments/Phase3_RR_V1_Safe_Retrain_v5.ipynb) (saved without outputs); `scripts/phase_03/train.py --recipe continue` retrains it with the notebook's settings.

## Notes
- Identified by the vote's records, which give its leaderboard score as 0.4278. Dev macro-F1 0.4107 (CL 0.3870, IT 0.4344); scripts/phase_03/infer.py gets 0.4100 from the saved checkpoint.
- Dev rose by 0.044 but the leaderboard score fell from 0.4311 to 0.4278: an epoch picked on 10 dev judgments did not carry over to the test set.

Earlier records described the Phase 3 runs as Legal-RoBERTa, InLegalBERT and Longformer models, LoRA/LoRMA/BitFit ensembles with asymmetric or BCE losses, and a 7-role task. No Phase 3 notebook uses any of those models, losses or ensembles; every one starts from the author's own Phase 1 models (V1, V2, V3 or the hybrid), as the course requires, and the task has 13 roles.
