# Submission 992721 (Phase 3: Rhetorical Role Prediction)

- **Submission ID:** `992721` (as recorded; awaiting the Codabench screenshot)
- **Recorded date:** 2026-10-16 15:39
- **Portal score:** **0.4337** (macro-F1 over the 13 roles on the hidden test set)
- **Status:** Selected

## Model
Not identified. Earlier records called this a weighted LoRA + LoRMA + BitFit ensemble on Legal-RoBERTa and InLegalBERT; no Phase 3 notebook builds such an ensemble or uses those models.

## Code
Not identified: nothing in the repository links a notebook to this score.

## Notes
- Highest recorded Phase 3 score; its prediction file is not in the repository. Submitted after the vote (by submission ID), so most likely from one of the later notebooks: LoRA, LoRMA+ and BitFit adapters on V1 (`Phase3_RR_V1_PEFT_LoRA_LoRMA_BitFit.ipynb`); the same plus distillation on V2 (`Phase3_RR_V2_PEFT_LoRA_LoRMA_BitFit_KD.ipynb`; dev macro-F1 0.3661 LoRA, 0.3696 LoRMA+, 0.2790 BitFit, 0.3255 LoRMA+ with distillation, from its run folder on the author's drive); LoRA, rsLoRA, LoRMA+ and a distilled student on V3 (`Phase3_RR_V3_LoRA_LoRMA_KD_Kaggle.ipynb`); or a tagger on the hybrid model (`phase_3_v4.ipynb`).
- Not recorded.

## What is archived
Nothing from this run. `artifacts/submission.zip` and `artifacts/v1_ensemble.zip` are the same file: a zip of the vote's run folder (8,174 bytes), most likely submission 990317. `artifacts/config.json` now says so; the config stored there before described Legal-RoBERTa and InLegalBERT adapters that no notebook uses.

Earlier records described the Phase 3 runs as Legal-RoBERTa, InLegalBERT and Longformer models, LoRA/LoRMA/BitFit ensembles with asymmetric or BCE losses, and a 7-role task. No Phase 3 notebook uses any of those models, losses or ensembles; every one starts from the author's own Phase 1 models (V1, V2, V3 or the hybrid), as the course requires, and the task has 13 roles.
