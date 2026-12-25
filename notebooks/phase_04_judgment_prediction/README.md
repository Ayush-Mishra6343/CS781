# Phase 4: Court Judgment Prediction (CJPE)

**Task:** predict whether an appeal was allowed (1) or dismissed (0) from the full judgment text. Scored by macro-F1.

- **Submitted run:** `1009439`, macro-F1 0.6886 on the test set (awaiting a Codabench screenshot).
- **Submitted model:** Hierarchical Local-Global SwiGLU-LoRMA (HLG), rank-blended with three earlier models. It was trained by a standalone script, not a notebook. That script is ported to [`scripts/phase_04/train.py`](../../scripts/phase_04/train.py), with the model in [`src/phase_04/hlg_model.py`](../../src/phase_04/hlg_model.py); `scripts/phase_04/infer.py blend` rebuilds the submitted predictions exactly.
- **This folder's notebook:** [`00_BEST_OFFICIAL_IMPLEMENTATION.ipynb`](00_BEST_OFFICIAL_IMPLEMENTATION.ipynb), identical to [`CS781_Phase4_CJPE_SwiGLU_LoRMA.ipynb`](CS781_Phase4_CJPE_SwiGLU_LoRMA.ipynb), trains the V4 hybrid model with rank-8 LoRA, the smallest member of the blend (weight 0.01, dev macro-F1 0.597). It is set up for Kaggle and was saved without outputs.

## How the submitted model works

1. Each judgment is cut into up to 8 windows of 512 tokens, spread evenly from the opening to the final order.
2. The frozen Phase 1 full-attention model reads each window. Rank-16 SwiGLU-LoRMA adapters on its attention projections are trained.
3. Each window's token vectors are pooled into one vector (mean plus attention pooling).
4. A 2-layer Transformer reads a learned verdict token followed by the window vectors; a linear layer on the verdict token gives the two class scores.
5. The model's probabilities are turned into ranks and blended with three earlier models (weights 0.85, 0.11, 0.03 and 0.01, threshold 0.56).

| | Dev macro-F1 |
|---|---|
| HLG model alone (epoch 5 of 6) | 0.6956 |
| Rank blend (weights and threshold chosen on dev) | 0.7008 |
| Submitted blend on the test set | 0.6886 |

Commands are in [`scripts/README.md`](../../scripts/README.md).

## Historical experiments

- [`CS781_Assignment_4_Questions_updated.ipynb`](historical_experiments/CS781_Assignment_4_Questions_updated.ipynb)
- [`CS781_Phase4_CJPE_V2_LoRMA_Plus_Stage2.ipynb`](historical_experiments/CS781_Phase4_CJPE_V2_LoRMA_Plus_Stage2.ipynb)
- [`Phase4_CJPE_V1_LoRA_Stage1.ipynb`](historical_experiments/Phase4_CJPE_V1_LoRA_Stage1.ipynb)
- [`Phase4_CJPE_V1_SoftPrompt_Adapter_Executed.ipynb`](historical_experiments/Phase4_CJPE_V1_SoftPrompt_Adapter_Executed.ipynb)
- [`Phase4_CJPE_V1_SoftPrompt_Adapter_Experiments.ipynb`](historical_experiments/Phase4_CJPE_V1_SoftPrompt_Adapter_Experiments.ipynb)
- [`Phase4_CJPE_V2_Improved.ipynb`](historical_experiments/Phase4_CJPE_V2_Improved.ipynb)
- [`Phase4_CJPE_V2_Improved_Local.ipynb`](historical_experiments/Phase4_CJPE_V2_Improved_Local.ipynb)
- [`Phase4_CJPE_V2_Improved_Local_Executed.ipynb`](historical_experiments/Phase4_CJPE_V2_Improved_Local_Executed.ipynb)
- [`Phase4_CJPE_V2_LoRMA_Plus_Stage2.ipynb`](historical_experiments/Phase4_CJPE_V2_LoRMA_Plus_Stage2.ipynb)
- [`Phase4_CJPE_V3_BitFit_Stage3.ipynb`](historical_experiments/Phase4_CJPE_V3_BitFit_Stage3.ipynb)
- [`Phase4_CJPE_V4_LoRA_Stage4.ipynb`](historical_experiments/Phase4_CJPE_V4_LoRA_Stage4.ipynb)
- [`Phase4_CJPE_V5_FromScratch_KD.ipynb`](historical_experiments/Phase4_CJPE_V5_FromScratch_KD.ipynb)
- [`V1_EXECUTED.ipynb`](historical_experiments/V1_EXECUTED.ipynb)
- [`V1_PRE_RUN.ipynb`](historical_experiments/V1_PRE_RUN.ipynb)
- [`swiglu_local_global_experiment_phase_4.ipynb`](historical_experiments/swiglu_local_global_experiment_phase_4.ipynb): a three-cell summary of the submitted model
