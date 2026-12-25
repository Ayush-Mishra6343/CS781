# Submission 987580 (Phase 3: Rhetorical Role Prediction)

- **Submission ID:** `987580` (as recorded; awaiting the Codabench screenshot)
- **Recorded date:** 2026-10-14 13:40
- **Portal score:** **0.3941** (macro-F1 over the 13 roles on the hidden test set)
- **Status:** Superseded

## Model
Tagger chosen by five-fold cross-validation over three heads on the same frozen V1 vectors (out-of-fold macro-F1: last-token BiLSTM 0.3696, pooled BiLSTM 0.2891, pooled BiLSTM with a CRF 0.2229), then retrained on train+dev for 11 epochs, the median best epoch of the folds.

## Code
[`Phase3_RR_V1_Sequence_CV_v4_fixed.ipynb`](../../../../notebooks/phase_03_rhetorical_role_classification/historical_experiments/Phase3_RR_V1_Sequence_CV_v4_fixed.ipynb) (saved without outputs); `scripts/phase_03/train.py --recipe refit` retrains it with the notebook's settings.

## Notes
- Identified by the vote's records, which give its leaderboard score as 0.3941. Out-of-fold macro-F1 0.3696.
- The lowest V1 leaderboard score, although its out-of-fold score matched the context tagger's dev score; training on dev left nothing to check the final model on.

Earlier records described the Phase 3 runs as Legal-RoBERTa, InLegalBERT and Longformer models, LoRA/LoRMA/BitFit ensembles with asymmetric or BCE losses, and a 7-role task. No Phase 3 notebook uses any of those models, losses or ensembles; every one starts from the author's own Phase 1 models (V1, V2, V3 or the hybrid), as the course requires, and the task has 13 roles.
