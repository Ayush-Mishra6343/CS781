# Phase 5 notebooks: legal statute identification

**Task:** predict which of 100 statutes a judgment applies (multi-label), scored by macro-F1. To train and run the model, use `scripts/phase_05/` (see the main README). The notebooks here are kept as a record.

## Main notebook

`00_BEST_OFFICIAL_IMPLEMENTATION.ipynb` (identical to `CS781_Phase5_LSI_Hierarchical_LoRMA.ipynb`) defines a model on the Phase 1 hybrid model (V4) with rank-32 SwiGLU-LoRMA adapters and statute queries, a 5-epoch training loop and one threshold per statute. No cell creates the model, so as saved it stops at the optimizer; it has no outputs. Without a trained checkpoint its last cell copies the archived prediction file instead of predicting, so it does not show how any submission was made.

## Historical experiments (all saved without outputs)

| Notebook | What it is | Recorded score |
|:---|:---|:---:|
| `CS781_Phase5_LSI_V1_SwiGLU_LoRMA.ipynb` | V1 HLG-SwiGLU-LoRMA baseline | 0.2244 (`1011978`) |
| `V2_KAGGLE_PARTIAL_FT.ipynb` | V2 encoder, partly fine-tuned | 0.2293 (`1013809`) |
| `V3_KAGGLE_ADALORA.ipynb` | V3 with AdaLoRA and one shared head | 0.3097 (`1012531`) |
| `V4_KAGGLE_HYBRID_LSI.ipynb` | V4 hybrid, one query per statute | 0.2356 (`1011971`) |
| `V3_ADALORA_APEX_R32.ipynb` | Larger V3 AdaLoRA (rank 32), written after the 0.3097 result | not recorded |
| `V1_LORMA_KD_FROM_V3.ipynb` | V1 student distilled from V3 | not recorded |
| `V4_SUPER_APEX_LSI.ipynb` | The main notebook's model (writes `v4_super_apex_submission.zip`) | not recorded |
| `CS781_Assignment_5_Questions.ipynb` | Course assignment 5, not the competition task | n/a |

Scores are matched to notebooks by the author's notes from 28 October 2026.
