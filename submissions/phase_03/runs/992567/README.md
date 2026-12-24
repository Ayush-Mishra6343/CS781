# Submission 992567 (Phase 3: Rhetorical Role Prediction)

- **Submission ID:** `992567` (as recorded; awaiting the Codabench screenshot)
- **Recorded date:** 2026-10-16 12:45
- **Portal score:** **0.4311** (macro-F1 over the 13 roles on the hidden test set)
- **Status:** Superseded

## Model
Not identified. Earlier records called this a standalone LoRA model trained with BCEWithLogitsLoss; no Phase 3 notebook uses that loss.

## Code
Not identified: nothing in the repository links a notebook to this score.

## Notes
- Submitted after the vote (by submission ID), so most likely from one of the later notebooks: LoRA, LoRMA+ and BitFit adapters on V1 (`Phase3_RR_V1_PEFT_LoRA_LoRMA_BitFit.ipynb`); the same plus distillation on V2 (`Phase3_RR_V2_PEFT_LoRA_LoRMA_BitFit_KD.ipynb`; dev macro-F1 0.3661 LoRA, 0.3696 LoRMA+, 0.2790 BitFit, 0.3255 LoRMA+ with distillation, from its run folder on the author's drive); LoRA, rsLoRA, LoRMA+ and a distilled student on V3 (`Phase3_RR_V3_LoRA_LoRMA_KD_Kaggle.ipynb`); or a tagger on the hybrid model (`phase_3_v4.ipynb`). It ties the context tagger's 0.4311, so it may also be a resubmission of that file.
- Not recorded.

Earlier records described the Phase 3 runs as Legal-RoBERTa, InLegalBERT and Longformer models, LoRA/LoRMA/BitFit ensembles with asymmetric or BCE losses, and a 7-role task. No Phase 3 notebook uses any of those models, losses or ensembles; every one starts from the author's own Phase 1 models (V1, V2, V3 or the hybrid), as the course requires, and the task has 13 roles.
