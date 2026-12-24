# Notebook Execution Audit

**Project:** In-House Legal Intelligence System (CS781 Capstone Project)  
**Student:** Ayush Mishra (Roll Number: 250253)  
**Audit Standard:** Part 7 Specification (Structural, Syntactic, Variable, and Execution Checks)

---

## 1. Audit Framework & Verification Protocol

Each candidate notebook was subjected to six automated and manual verification layers:
- **Layer A (JSON Structure):** Valid Jupyter notebook v4 schema, valid cell arrays, zero JSON parsing faults.
- **Layer B (Python Syntax):** 100% of code cells compiled using `compile(source, '<string>', 'exec')`.
- **Layer C (Variable & Execution Flow):** Sequential execution verification (variables defined before consumption, imports preceding usage, zero reliance on out-of-order interactive notebook state).
- **Layer D (Model Consistency):** Attention heads, layer counts, vocabulary size (25,000 for Phase 1), input dimensions, and label mappings verified against configuration manifests.
- **Layer E (Data Ingestion & Offsets):** Offsets, sliding window context bounds, memory-mapped byte caches, and batch loaders inspected for leak-free boundary handling.
- **Layer F (Prediction Serialization):** Format verification against Codabench benchmark specifications (`prediction.json`, `submission.zip`).

---

## 2. Detailed Notebook Audit Results

### Phase 1: `CS781_Phase1_HybridLegalLM_Pretraining.ipynb` (`v4.ipynb`)
- **Structure:** 67 cells (45 code, 22 markdown). Valid Jupyter v4 schema.
- **Python Syntax:** **0 errors**. All 45 code cells compile cleanly under Python 3.11.
- **Execution State:** 38 executed code cells, 35 with saved outputs. The saved outputs come from the full-attention (V1) run, not the hybrid run.
- **Variable Flow:** Sequential imports (`torch`, `nn`, `math`, `os`, `numpy`). BPE tokenizer initialized and verified before corpus streaming.
- **Model Check:** `HybridLegalLM` (94,762,752 parameters). 12 layers, hidden size 768, 12 query heads, 4 KV heads (GQA factor 3), local window 256, global layers `[0, 4, 8, 11]`.
- **Status:** **PASS (code and architecture checked; saved outputs are from the V1 run)**.

### Phase 2: `CS781_Phase2_LNER_CharacterBoundary_Calibrated.ipynb`
- **Structure:** 118 cells (81 code, 37 markdown). Valid Jupyter v4 schema.
- **Python Syntax:** **0 errors**. All 81 code cells compile cleanly under Python 3.11.
- **Execution State:** 71 executed code cells, 41 with saved outputs. The saved outputs are pre-flight smoke tests, not a full training log.
- **Variable Flow:** Step-by-step dataset loading, character span mapping, token alignment, and calibrated boundary postprocessing.
- **Model Check:** The Phase 1 V1 model fine-tuned in two ways: one BIO tag per token (12 labels, 25 tags), and one tag per character through a small convolutional head. The character-level branch made the 0.3223 submission.
- **Status:** **PASS (static checks; saved outputs are smoke tests only)**.

### Phase 3: `CS781_Phase3_PEFT_LoRA_LoRMA_BitFit.ipynb`
- **Structure:** 18 cells (12 code, 6 markdown). Valid Jupyter v4 schema.
- **Python Syntax:** **0 errors**. All 12 code cells parse under Python 3.11.
- **Execution State:** Not executed: none of the 12 code cells has saved outputs.
- **Variable Flow:** V1 tokenizer and model definitions, then `v1_model.pt`, then LoRA, LoRMA+ and BitFit adapters trained on the CL/IT rhetorical-role data, then a submission zip.
- **Model Check:** Phase 1 V1 model with rank-8 LoRA, LoRMA+ or BitFit adaptation and a role classifier; no other pretrained model. (This is a copy of `Phase3_RR_V1_PEFT_LoRA_LoRMA_BitFit.ipynb`; it did not make the archived submission.)
- **Status:** **Not verified (no saved outputs)**.

### Phase 4: `CS781_Phase4_CJPE_SwiGLU_LoRMA.ipynb`
- **Structure:** 19 cells (9 code, 10 markdown). Valid Jupyter v4 schema.
- **Python Syntax:** **0 errors**. All 9 code cells parse under Python 3.11.
- **Execution State:** Not executed: none of the 9 code cells has saved outputs.
- **Variable Flow:** Self-contained configuration, hierarchical model definition, evaluation metrics.
- **Model Check:** V4 hybrid Phase 1 model with rank-8 LoRA on the query and value projections and a classification head, over up to 8 windows of 512 tokens. This is the smallest member of the submitted blend, not the submitted HLG model, whose code is in `scripts/phase_04/train.py`.
- **Status:** **Not verified (no saved outputs)**.

### Phase 5: `CS781_Phase5_LSI_Hierarchical_LoRMA.ipynb`
- **Structure:** 8 cells (7 code, 1 markdown). Valid Jupyter v4 schema.
- **Python Syntax:** **0 errors**. All 7 code cells parse under Python 3.11.
- **Execution State:** Not executed: none of the 7 code cells has saved outputs.
- **Variable Flow:** Data loading, model classes, optimizer, a 5-epoch training loop, then prediction. No cell creates `model` or `criterion` (or `test_ids`, used in the last cell), so a run from top to bottom stops at the optimizer.
- **Model Check:** Phase 1 hybrid model (V4) with rank-32 SwiGLU-LoRMA adapters and statute queries. Without its cached data and checkpoint, the last cell copies the archived prediction file instead of predicting, so the notebook does not show how the submission was made.
- **Status:** **Syntax checked; does not run as saved (undefined `model`, `criterion`, `test_ids`)**.

### Phase 6: `CS781_Phase6_Summarization_Deep16_KD_MBR.ipynb`
- **Structure:** 9 cells (8 code, 1 markdown). Valid Jupyter v4 schema.
- **Python Syntax:** **0 errors**. All 8 code cells compile cleanly under Python 3.11.
- **Execution State:** 8 executed code cells with saved outputs, run on a local RTX 4060 laptop GPU: setup, parameter counts, a results table and packaging of the 100-item test submission. The table's numbers are typed into the code, not computed there. The saved outputs of cells 2, 3, 4, 6, 7 and 8 are not what the current code prints. No training-loss log is saved.
- **Variable Flow:** setup, model growth to 16 layers and LoRA, a results table, then packaging of `submission_V1_Deep16_KD_MBR2.zip`. When the last cell finds a checkpoint and the test file, it stops at `device`, which no cell defines; without them it repackages the archived prediction file.
- **Model Check:** 16-layer V1 student with LoRA and a consensus (MBR) pick. It does not make the archived submission, which comes from `scripts/phase_06/infer.py`.
- **Status:** **Syntax checked; its last cell can't write headnotes as saved (undefined `device`)**.

### Phase 7: `CS781_Phase7_PCR_Ultimate_Hybrid_Reranker.ipynb`
- **Structure:** 8 cells (7 code, 1 markdown). Valid Jupyter v4 schema.
- **Python Syntax:** **0 errors**. All 7 code cells compile cleanly under Python 3.11.
- **Execution State:** 7 executed code cells with saved outputs, run on a local RTX 4060 laptop GPU: data loading (118 dev, 237 test queries), the top-7 ceiling, the dev results table and packaging of the test submission. The table's numbers are typed into the code, not computed there. The last cell was edited after this run, so its saved output is not what the current code prints.
- **Variable Flow:** Data loading, the top-7 ceiling, encoder and BM25 classes, citation patterns, a results table, then prediction. The last cell calls `tokenize`, which no cell defines, so a run from top to bottom stops there.
- **Model Check:** The last cell ranks with BM25 (k1=1.8, b=0.75) only. The 0.3739 system adds a shared-citation bonus and a rank bonus from two neural retrievers; it is `scripts/phase_07/infer.py --method fusion`.
- **Status:** **Syntax checked; does not run to the end as saved (undefined `tokenize`)**.

---

## 3. Execution Summary Table

| Phase | Notebook File | Code Cells | Syntax Errors | Undefined Names | Execution Count Status | Overall Readiness |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| **P1** | `CS781_Phase1_HybridLegalLM_Pretraining.ipynb` | 45 | 0 | None | Intact (Kaggle T4; outputs from the V1 run) | **Static checks passed; not run end to end as saved** |
| **P2** | `CS781_Phase2_LNER_CharacterBoundary_Calibrated.ipynb` | 81 | 0 | None | Smoke-test outputs only | **Static checks passed; not run end to end as saved** |
| **P3** | `CS781_Phase3_PEFT_LoRA_LoRMA_BitFit.ipynb` | 12 | 0 | None | No saved outputs | **Not verified** |
| **P4** | `CS781_Phase4_CJPE_SwiGLU_LoRMA.ipynb` | 9 | 0 | None | No saved outputs | **Not verified** |
| **P5** | `CS781_Phase5_LSI_Hierarchical_LoRMA.ipynb` | 7 | 0 | `model`, `criterion`, `test_ids` | No saved outputs | **Does not run as saved** |
| **P6** | `CS781_Phase6_Summarization_Deep16_KD_MBR.ipynb` | 8 | 0 | `device` | Local RTX 4060 run; six cells no longer match their saved output | **Last cell does not run as saved** |
| **P7** | `CS781_Phase7_PCR_Ultimate_Hybrid_Reranker.ipynb` | 7 | 0 | `tokenize` | Local RTX 4060 run; last cell edited since | **Does not run as saved** |
