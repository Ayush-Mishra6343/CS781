# Phase 2 notebooks: legal named entity recognition

**Task:** mark legal entities in a judgment with exact character spans and one of 12 labels, scored by strict macro-F1. To train and run the model, use `scripts/phase_02/` (see the main README). The notebooks here are kept as a record.

## Main notebook

`00_BEST_OFFICIAL_IMPLEMENTATION.ipynb` (identical to `CS781_Phase2_LNER_CharacterBoundary_Calibrated.ipynb`) loads the Phase 1 V1 model and the Phase 2 data, checks how gold spans line up with tokens, and fine-tunes V1 in two ways: one BIO tag per token (3 epochs), and one tag per character through a small convolutional head (6 epochs, then one score bias per label tuned on 7 validation judgments). The character-level branch, in the last five code cells, made the 0.3223 submission; `scripts/phase_02/` is a port of it. The saved outputs cover the data checks and smoke tests only, not training.

## Historical experiments

| Notebook | What it is | Recorded score |
|:---|:---|:---:|
| `Legal_NER_Phase2_CharacterBoundary_6Epoch_Calibrated_FIXED.ipynb` | Same code as the main notebook | 0.3223 (`974876`) |
| `Legal_NER_Phase2_Character_Boundary_Experiment.ipynb`, `Legal_NER_Phase2_CharacterBoundary_Antigravity_Edited.ipynb` | Earlier and edited versions of the character-level experiment | not recorded |
| `Legal_NER_Phase2_V1_Recovery_Control_Single_Submission.ipynb` (and its `_Antigravity_Reviewed` copy) | Rerun of the character-level model, with a multi-scale convolution head | 0.2931 (`975680`) |
| `Legal_NER_Phase2_V1_5Fold_OOF_Ensemble.ipynb` | Five V1 token-level models, one per fold | 0.3092 (`976720`) |
| `Legal_NER_Phase2_V2_LORMA_CharacterBoundary.ipynb` (and its `_Antigravity_Reviewed` copy) | Phase 1 V2 encoder with rank-8 LoRMA adapters and the character-level head | 0.1386 (`975506`) |
| `Legal_NER_Phase2_V1_0p323_Rescue.ipynb` (and its `_Antigravity_Reviewed` copy) | Character-level model with a minimum span length and an all-data refit | not recorded |
| `Legal_NER_Phase2_V1_BestBranch_ValidationSelected.ipynb` | Token-level branch with averaged window scores and bias calibration. Its statement that the 0.3223 file came from the token-level branch is wrong (see `submissions/phase_02/README.md`) | not recorded |
| `Legal_NER_Phase2_V1_Decoder_Repair_Cells.ipynb`, `Legal_NER_Phase2_V1_Decoder_Repair_Reviewed.ipynb` | Decoder fixes for the five-fold models | not recorded |
| `Legal_NER_Phase2_Uploaded_Hybrid_LORMA_KD_DEVICE_FIXED.ipynb`, `Legal_NER_Phase2_Uploaded_Hybrid_LORMA_KD_Single_Submission.ipynb` | Phase 1 hybrid model with LoRMA adapters and distillation | not recorded |
| `V1_Phase2_LNER_*.ipynb` (7) | Early V1 pipelines: data preparation and token-level tagging; two also contain LoRMA and distillation code | not recorded |

Saved with outputs: the main notebook (and its `_FIXED` copy), the two other character-level versions and the seven `V1_Phase2_LNER_*` notebooks. The rest were saved without outputs. Scores are matched to notebooks as explained in `submissions/phase_02/README.md`.
