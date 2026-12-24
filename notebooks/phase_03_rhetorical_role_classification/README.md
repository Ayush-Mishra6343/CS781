# Phase 3 notebooks: rhetorical role prediction

`scripts/phase_03/` ports the V1 notebooks that made the archived submission (see
[`submissions/phase_03/`](../../submissions/phase_03/)). Every Phase 3 notebook here was saved without outputs.

`00_BEST_OFFICIAL_IMPLEMENTATION.ipynb` and `CS781_Phase3_PEFT_LoRA_LoRMA_BitFit.ipynb` are copies of
`historical_experiments/Phase3_RR_V1_PEFT_LoRA_LoRMA_BitFit.ipynb` (LoRA, LoRMA+ and BitFit adapters on V1). Despite
the name, they did not make the archived submission, and no recorded score is tied to them.

| Notebook (in `historical_experiments/`) | Phase 1 model | What it does | Result |
|:---|:---:|:---|:---|
| `Phase3_RR_V1_Baseline.ipynb` | V1 | Classifies each sentence on its own | dev 0.3038 |
| `Phase3_RR_V1_Balanced_Context_v3_Codabench.ipynb` | V1 | A sentence classifier with CL/IT-balanced batches (dev 0.2952), then the context tagger: frozen V1 sentence vectors and a 2-layer BiLSTM over the judgment | dev 0.3671; leaderboard 0.4311 |
| `Phase3_RR_V1_Sequence_CV_v4.ipynb`, `Phase3_RR_V1_Sequence_CV_v4_fixed.ipynb` | V1 | Five-fold cross-validation over three taggers, then the best refit on train+dev | out-of-fold 0.3696; leaderboard 0.3941 |
| `Phase3_RR_V1_Safe_Retrain_v5.ipynb` | V1 | Continues the context tagger at a low learning rate; keeps it only if dev improves by 0.01 | dev 0.4107; leaderboard 0.4278 |
| `Phase3_RR_V1_Three_Model_Ensemble_v8.ipynb` | none | Majority vote of the three taggers' saved predictions | most likely 0.4292 (the archived file) |
| `Phase3_RR_V1_PEFT_LoRA_LoRMA_BitFit.ipynb` | V1 | LoRA, LoRMA+ and BitFit adapters | no recorded result |
| `Phase3_RR_V2_PEFT_LoRA_LoRMA_BitFit_KD.ipynb` | V2 | LoRA, LoRMA+, BitFit and LoRMA+ with distillation, each followed by a context tagger | dev 0.3661, 0.3696, 0.2790, 0.3255 (run folder on the author's drive) |
| `Phase3_RR_V3_LoRA_LoRMA_KD_Kaggle.ipynb`, `phase_3_v3.ipynb` | V3 | LoRA, rsLoRA, LoRMA+ and a smaller distilled student | no recorded result |
| `phase_3_v4.ipynb` | hybrid | Frozen hybrid sentence vectors and a document BiLSTM, averaged with a reference model's probabilities | no recorded result |

Dev scores are the mean of the CL and IT macro-F1 over all 13 roles.

Not Phase 3: `CS781_Assignment3_work_so_far*.ipynb`, `CS781_Assignment_3_*.ipynb`, `assignment3_instruction_aligned.ipynb`
and `notebook.ipynb` are the course's Assignment 3 (a decoder-only language model); `CS781_Assignment_4_Kaggle.ipynb` and
`CS781_Assignment4_actual_run_results.ipynb` are Assignment 4 (GPT-2 on IMDb: decoding, prompting, PEFT, quantization and
distillation).
