# Submission 987393 (Phase 3: Rhetorical Role Prediction)

- **Submission ID:** `987393` (as recorded; awaiting the Codabench screenshot)
- **Recorded date:** 2026-10-14 09:15
- **Portal score:** **0.4311** (macro-F1 over the 13 roles on the hidden test set)
- **Status:** Superseded

## Model
Context tagger: the frozen Phase 1 V1 model turns each sentence into one vector (its final state at the sentence's last token), and a two-layer bidirectional LSTM reads a judgment's vectors in order and picks one of the 13 roles for each sentence. Trained on the training split and kept at its best dev epoch (11 of 12).

## Code
[`Phase3_RR_V1_Balanced_Context_v3_Codabench.ipynb`](../../../../notebooks/phase_03_rhetorical_role_classification/historical_experiments/Phase3_RR_V1_Balanced_Context_v3_Codabench.ipynb) (saved without outputs); `scripts/phase_03/train.py --recipe context` retrains it with the notebook's settings.

## Notes
- Identified by the later notebooks: the continuation run's comparison file records this tagger's leaderboard score as 0.4311, and the vote calls it the known 0.4311 submission. Of the two 0.4311 submissions this is the earlier. Dev macro-F1 0.3671 (CL 0.3297, IT 0.4045); scripts/phase_03/infer.py gets 0.3680 from the saved checkpoint.
- Best single tagger on the leaderboard. Its weakest frequent role is ArgumentPetitioner (dev F1 0.27 over 400 sentences); Dissent and PrecedentOverruled never occur in the dev split.

Earlier records described the Phase 3 runs as Legal-RoBERTa, InLegalBERT and Longformer models, LoRA/LoRMA/BitFit ensembles with asymmetric or BCE losses, and a 7-role task. No Phase 3 notebook uses any of those models, losses or ensembles; every one starts from the author's own Phase 1 models (V1, V2, V3 or the hybrid), as the course requires, and the task has 13 roles.
