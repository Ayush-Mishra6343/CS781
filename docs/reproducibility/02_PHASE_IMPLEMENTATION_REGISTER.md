# Phase Implementation Register

**Project:** In-House Legal Intelligence System (CS781 Capstone Project)  
**Student:** Ayush Mishra (Roll Number: 250253)  
**Audit Standard:** Part 4 Specification (Evidence-Backed Implementation Selection)

---

## 1. Master Implementation Register

| Phase | Candidate Notebook | Model / Version | Associated Checkpoint | Local Result | Official Submission | Selected Repository Version | Primary Evidence |
|:---:|:---|:---|:---|:---|:---|:---|:---|
| **Phase 1** | `v4.ipynb` | `HybridLegalLM` (94.76M params, 12 layers, 768 hidden, 12 Q heads, 4 KV heads [GQA], sliding local 256 + global window [0, 4, 8, 11]) | `cs781_phase1_hybrid/` config & weights | Val Loss: 3.0554, PPL: 21.23 (full attention: 3.0722, 21.59) | ID `959798` (`prediction.zip`) - Score: **0.8308** | `v4.ipynb` (`CS781_Phase1_HybridLegalLM_Pretraining.ipynb`) | Notebook code is the hybrid model, but its saved outputs come from the full-attention (V1) run. The archived `prediction.zip` is byte-identical to the prefix-LM (V3) predictions. |
| **Phase 2** | `CS781_Phase2_LNER_CharacterBoundary_Calibrated.ipynb` (the character-level cells at the end); ported to `scripts/phase_02/train.py` | Phase 1 V1 model, fully fine-tuned, with a character-level tagging head (character embedding, token state, position in the token, two 1-D convolutions, 25 BIO tags); one score bias per label tuned on 7 validation judgments | Not kept | Not saved for the submitted model | ID `974876` (`submission.zip`) - Score: **0.3223** | `scripts/phase_02/train.py`, `scripts/phase_02/infer.py`, `scripts/phase_02/evaluate.py` | The archived `prediction.json` is the submitted file (compressed, it has exactly the recorded zip size). The earlier entry (RoBERTa, threshold 0.42, calibrated F1 0.7226) is not supported by any file. |
| **Phase 3** | `Phase3_RR_V1_Balanced_Context_v3_Codabench.ipynb`, `Phase3_RR_V1_Sequence_CV_v4_fixed.ipynb`, `Phase3_RR_V1_Safe_Retrain_v5.ipynb`, `Phase3_RR_V1_Three_Model_Ensemble_v8.ipynb`; ported to `scripts/phase_03/` | Three taggers on frozen Phase 1 V1 sentence vectors (2-layer BiLSTM, 3,684,877 parameters each), combined by majority vote | Tagger checkpoints on the author's drive (about 15 MB each), not in the repository | Dev macro-F1 0.3671 (context) and 0.4107 (continued); the scripts reproduce both within 0.001 | Archived file: the vote, most likely ID `990317` - Score: **0.4292**; highest recorded ID `992721` - Score: **0.4337** (model not identified) | `scripts/phase_03/` | The archived `prediction.json` equals the vote of the three taggers' saved test predictions; `infer.py` rebuilds 2,192 of its 2,197 roles from the checkpoints. |
| **Phase 4** | Standalone training script (not in the repository; ported to `scripts/phase_04/train.py`) | Hierarchical Local-Global SwiGLU-LoRMA: frozen Phase 1 V1 model + rank-16 SwiGLU-LoRMA adapters, up to 8 windows of 512 tokens, 2-layer document Transformer; rank-blended with three earlier models | `v1_hlg_swiglu_lorma_best.pt` (pooler and document Transformer only; the adapter weights were not saved) | Dev macro-F1: HLG alone 0.6956 (epoch 5); blend 0.7008 (weights and threshold chosen on dev) | ID `1009439` (`swiglu_local_global_experiment_phas.zip`) - Score: **0.6886** | `scripts/phase_04/train.py`, `scripts/phase_04/infer.py` | `infer.py blend` rebuilds the submitted predictions exactly (1,517 of 1,517). The training history records dev macro-F1 0.6072, 0.6576, 0.6622, 0.6728, 0.6956 and 0.6779 for epochs 1 to 6. |
| **Phase 5** | Not in the repository (the submission is an ensemble whose code was not kept); the V1 baseline is ported to `scripts/phase_05/train.py` | V1 HLG-SwiGLU-LoRMA: frozen Phase 1 V1 model + rank-16 SwiGLU-LoRMA on the query and value projections, up to 4 windows of 512 tokens, 2-layer cross-window Transformer, one query per statute | Not kept (the V1 baseline's dev probabilities were kept) | Dev macro-F1 (V1 baseline): 0.2212 at threshold 0.08; micro-F1 0.3766 | ID `1016342` (`phase_5_ensemble.zip`) - Score: **0.3700** | `scripts/phase_05/train.py`, `scripts/phase_05/evaluate.py` | The ensemble can't be rebuilt. `evaluate.py` scores the V1 baseline's saved dev probabilities at exactly the original 0.221151. |
| **Phase 6** | None (the archived file comes from scripts; `CS781_Phase6_Summarization_Deep16_KD_MBR.ipynb` is an earlier pipeline) | V2 with LoRA writes an evidence block, the Phase 1 V1 model writes the headnote, clean-up, six hand edits | `v2_teacher_lora_best.pt` (V2 adapters; the V1 fine-tune's file is empty) | BERTScore F1 0.8223 on the first 100 of the 701 validation judgments | ID `1029981` recorded at **0.8363** (probably another upload; awaiting the screenshot) | `scripts/phase_06/` | `scripts/phase_06/infer.py` rebuilds `best_official/prediction.json` byte for byte |
| **Phase 7** | `CS781_Phase7_PCR_Ultimate_Hybrid_Reranker.ipynb` | BM25 + shared-citation bonus + rank bonus from two fine-tuned neural retrievers | E1/E4 dual-encoder checkpoints (external archive; see `checkpoints/CHECKPOINT_MANIFEST.csv`) | Dev Micro-F1@7: 0.4125 on 118 queries (tuned on dev) / Official Test Score: 0.3739 | ID `1039640` (`submission_E6_Hybrid_Reranker.zip`) - Score: **0.3739** | `CS781_Phase7_PCR_Ultimate_Hybrid_Reranker.ipynb` | Generates complete ranking across 237 official test queries, packages `submission_E6_Hybrid_Reranker.zip` matching Codabench ID 1039640. `scripts/phase_07/infer.py --method fusion` reproduces it exactly (237 of 237). |

---

## 2. Distinction Between Evaluation Splits

To ensure scientific and reporting integrity, development metrics must never be conflated with official benchmark scores:

1. **Phase 1 (Pretraining):**
   - *Local Validation Metric:* Validation Loss: 3.0554, Perplexity: 21.23 for the hybrid model on the 5M held-out tokens (full attention: 3.0722, 21.59). Re-measured with `scripts/phase_01/evaluate.py`.
   - *Official Codabench Score:* 0.8308 (evaluated on unreleased prompt continuations).
2. **Phase 2 (Legal NER):**
   - *Local validation score:* not saved for the submitted model. The token-level branch of the same notebook reached strict macro-F1 0.1623 on the 7 validation judgments; a later character-level rerun reached 0.2755 after calibration.
   - *Official Codabench Score:* 0.3223 strict macro-F1 (awaiting the screenshot).
3. **Phase 3 (rhetorical roles):**
   - *Dev macro-F1 (13 roles, mean of CL and IT):* 0.3671 for the V1 context tagger and 0.4107 for the continued tagger, from their saved checkpoints; `scripts/phase_03/infer.py` reproduces both within 0.001.
   - *Official Codabench Score:* 0.4337 highest recorded (model not identified); the archived file is a three-tagger vote, most likely 0.4292.
4. **Phase 4 (CJPE):**
   - *Dev macro-F1 (notebook output):* standalone 0.6956 at the best epoch (0.6779 at epoch 6); rank blend of four models 0.7008, with weights and threshold chosen on dev.
   - *Official Codabench Score:* 0.6886 (the rank blend; `scripts/phase_04/infer.py blend` rebuilds its test predictions exactly).
5. **Phase 5 (LSI):**
   - *Local dev macro-F1:* 0.2212 for the V1 baseline, the only Phase 5 model whose dev outputs were kept. There is no dev score for the submitted ensemble.
   - *Official Codabench Score:* 0.3700 for the ensemble (awaiting the screenshot).
6. **Phase 6 (Summarization):**
   - *Local validation:* the rebuilt pipeline scores BERTScore F1 0.8223 on the first 100 of the 701 validation judgments (ROUGE-L 0.1753). The submitted run's own 0.8367 built its validation evidence from the reference headnotes. The kept file `results/phase_06/val_metrics_ties_champion.json` belongs to a TIES-merged checkpoint that did not make the archived file (BERTScore F1 0.8207).
   - *Official Codabench Score:* 0.8363 BERTScore F1, recorded for submission 1029981; the best identified upload is 1026947 (0.8362).
7. **Phase 7 (PCR):**
   - *Dev Micro-F1@7:* 0.4125 on the 118 dev queries (MRR 0.8463; BM25 alone 0.3613). The bonus weights were tuned on this set.
   - *Official Codabench Score:* 0.3739 on hidden competition test queries.
