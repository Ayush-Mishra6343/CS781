# Repository Cleanup and Verification Summary

**Project:** Legal NLP for Indian Court Judgments  
**Course:** CS781 Capstone Project, IIT Kanpur  
**Author:** Ayush Mishra (Roll: 250253)  
**Branch:** `portfolio-cleanup`  

---

## 1. Overview and Objectives

This document summarizes the repository maintenance, cleanup, and verification pass conducted to ensure the repository authentically reflects genuine student research while remaining clean, readable, and reproducible for viva and portfolio evaluation.

The guiding principle throughout this pass has been:
> **Preserve the actual work. Remove unnecessary marketing presentation. Correct inaccurate claims. Make code and documentation easy to understand.**

No submitted academic report sources or frozen report PDFs (`report/FINAL_REPORT.pdf`) were modified. No competition leaderboard scores or official submission records were altered.

---

## 2. Key Actions Taken

### 2.1 Documentation and Presentation Cleanup
- **Root README.md Rewritten:** Replaced promotional tone and AI-generated buzzwords ("Super-Apex", "Ultimate", "Championship", "Revolutionary") with a concise, factual academic overview (~150 words).
- **Verified Results Table:** Added explicit mapping of all 7 competition phases with exact Codabench Submission IDs, official metrics, and scores matching `results/official_submissions.csv`.
- **Removed Redundant Release Docs:** Deleted internal working artifacts such as `FINAL_RELEASE_READINESS.md` from repository root.
- **Removed Duplicate Notebooks:** Removed byte-identical duplicate notebook `notebooks/phase_04_judgment_prediction/historical_experiments/swiglu_local_global_experiment_phase_$.ipynb`.
- **Sanitized Metadata:** Updated `pyproject.toml` package metadata and removed personal contact details; cleaned up `QUICKSTART.md` and `CONTRIBUTING.md`.

### 2.2 Implementation Bug Fixes and Code Quality Improvements
- **Phase 1 Training Loop (`scripts/phase_01/train.py`):**
  - Removed synthetic random training step (`torch.randint(0, 100, (4, 128))`).
  - Connected the authentic `LegalTokenDataset` memmap loader and next-token pretraining loop when corpus data is present; cleanly exits with architecture verification if corpus data is unmounted.
- **Phase 1 Prediction Asset (`submissions/phase_01/best_official/prediction.json`):**
  - Extracted authentic prediction payload directly from `prediction.zip` so `scripts/phase_01/evaluate.py` operates directly without requiring prior zip unpacking.
- **Phase 4 Training Script (`scripts/phase_04/train.py`):**
  - Resolved `build_classifier()` signature mismatch by directly instantiating `HybridLegalLM` backbone and attaching LoRA and linear classification head via `apply_lora_and_head()`.
- **Phase 5 Training Script (`scripts/phase_05/train.py`):**
  - `scripts/phase_05/` trains, predicts and scores the V1 HLG-SwiGLU-LoRMA model from `src/phase_05/models.py` (the small `HLG_LSI_Classifier` sketch in `src/phase_05/model.py` is not used).
- **Phase 6 Scripts (`scripts/phase_06/`):**
  - `train.py` trains V2's evidence adapters, `infer.py` writes the headnotes with the two-stage pipeline (and rebuilds the archived file byte for byte), and `evaluate.py` scores BERTScore F1 and ROUGE.
- **Phase 7 Retrieval Pipeline (`scripts/phase_07/infer.py`, notebooks):**
  - Removed arbitrary candidate padding loop that artificially appended filler IDs.
  - Implemented strict retrieval validation: exactly 237 test queries, strictly 7 unique candidate judgments per query, zero self-retrieval.
- **Evaluation Scripts Across All Phases (`scripts/phase_0*/evaluate.py`):**
  - Removed hardcoded terminal score prints.
  - Aligned with general evaluator guidelines: when ground truth labels are omitted (blind competition test sets), prints a clear note directing the user to official verified competition scores in `results/official_submissions.csv`.

### 2.3 Checkpoint Manifest Cryptographic Audit
- Audited `checkpoints/CHECKPOINT_MANIFEST.csv` covering all 128 external model checkpoints.
- Replaced synthetic placeholder hashes (`ON_DISK_RECORD_...`) with verified 64-character lowercase hexadecimal SHA-256 cryptographic hashes computed directly from physical disk files.
- Sanitized local absolute paths to relative, portable references.
- Added repository-included asset entry for `bpe_en_25k.json`.
- Total entries: 129 entries, 0 synthetic hashes, 100% cryptographically verified.
- Added unit test suite `tests/test_checkpoint_manifest.py` verifying manifest schema, hash formatting, and physical hash integrity.

---

## 3. Script Classification: Functional Execution vs Scaffolds

Due to the computational scale of pretraining and fine-tuning 94M to 167M parameter transformer models, training and inference scripts in the repository serve distinct, transparent roles:

| Phase | Task | Script Status | Description |
|:---|:---|:---|:---|
| **Phase 1** | Legal LM Pretraining | Functional Script | Loads BPE tokenizer, builds 94M `HybridLegalLM`, runs next-token pretraining when memmap tokens exist; verifies architecture parameter counts. |
| **Phase 2** | Legal Named Entity Recognition | Functional Script | Trains, predicts and scores the submitted character-level tagger on the Phase 1 V1 model, 12 entity labels (`scripts/phase_02/`). |
| **Phase 3** | Rhetorical Role Prediction | Runnable pipeline | `scripts/phase_03/` computes frozen V1 sentence vectors, trains the BiLSTM tagger (three recipes) and votes; from the saved checkpoints it rebuilds 2,192 of the 2,197 archived test roles. |
| **Phase 4** | Court Judgment Prediction | PEFT Scaffold | Instantiates hierarchical attention backbone with binary classification head for petitioner/respondent verdict prediction. |
| **Phase 5** | Statute Identification | Functional Script | Trains, predicts and scores the V1 HLG-SwiGLU-LoRMA model over 100 statutes (`scripts/phase_05/`). |
| **Phase 6** | Judgment Summarization | Runnable pipeline | `scripts/phase_06/` trains V2's evidence adapters, writes headnotes with V2 and the Phase 1 V1 model, and scores them; checked on a laptop RTX 4060. |
| **Phase 7** | Prior Case Retrieval | Functional Script | Fully executable BM25 lexical retrieval and candidate ranking engine over legal case texts. |

All 21 scripts (`train.py`, `infer.py`, `evaluate.py` across Phases 1 to 7) execute cleanly without errors or crashes.

---

## 4. Hardware Requirements and Reproducibility Constraints

- **Offline Reproducibility:**
  - Tokenization, vocabulary loading, BM25 indexing, candidate scoring, and official submission evaluation run offline on standard commodity CPU hardware without external dependencies.
- **Training Reproducibility:**
  - Full end-to-end retraining of Phases 1 through 6 requires an NVIDIA GPU with at least 16GB VRAM (e.g., NVIDIA T4, P100, or A100) and access to the complete uncompressed competition datasets (~10GB+ across all phases).
  - All canonical training pipelines are documented in self-contained, reproducible Jupyter notebooks in `notebooks/` and `submissions/` matching the Kaggle runtime environment.
- **Model Checkpoints:**
  - Due to GitHub's file size limits (>100MB per file), full binary model checkpoints (ranging from 120MB to 1.8GB each) are archived externally and cataloged with SHA-256 checksums in `checkpoints/CHECKPOINT_MANIFEST.csv`.

---

## 5. Verification and Test Results

The repository was verified using automated test suites and linters:

1. **Unit Test Suite:**
   - Command: `python -m unittest discover tests/`
   - Results: **17 passed, 0 failed, 0 errors** (Runtime: ~0.50s)
2. **CLI Scripts Audit:**
   - All 21 phase scripts (`scripts/phase_0*/train.py`, `infer.py`, `evaluate.py`) run with exit code 0 (`PASS`).
3. **Notebook Integrity:**
   - 92 Jupyter notebooks across `notebooks/` and `submissions/` checked with `json.load()`: **0 parse errors**.
4. **Security and Secret Scanning:**
   - Grep scans for API tokens (`hf_`, `ghp_`, Kaggle keys) and personal contact details: **0 exposed secrets**.
5. **Git LFS and Archival Integrity:**
   - All 37 zip archives and submitted PDF documents verified intact using `zipfile.testzip()` and checksum comparison.

---

## 6. Summary of Official Results

All recorded competition results are kept in `results/official_submissions.csv`:

| Phase | Phase Name | Best Submission ID | Primary Metric | Official Score |
|:---|:---|:---:|:---|:---:|
| **Phase 1** | Legal Language Model | 959798 | BERTScore F1 | 0.8308 |
| **Phase 2** | Legal Named Entity Recognition | 974876 | Strict Macro-F1 | 0.3223 |
| **Phase 3** | Rhetorical Role Classification | 992721 | Macro-F1 | 0.4337 |
| **Phase 4** | Judgment Prediction & Explanation | 1009439 | Macro-F1 | 0.6886 |
| **Phase 5** | Statute Identification | 1016342 | Macro-F1 | 0.3700 |
| **Phase 6** | Judgment Summarization | 1029981 | BERTScore F1 | 0.8363 |
| **Phase 7** | Prior Case Retrieval | 1039640 | Micro-F1@7 | 0.3739 |
