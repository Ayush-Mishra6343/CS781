# The Seven Main Notebooks

This directory contains the primary research notebooks corresponding to each phase of the In-House Legal Intelligence System.

---

## Directory Index

| Phase Directory | Notebook File | Focus Architecture & Milestone |
|:---|:---|:---|
| `phase_01_legal_language_model/` | `CS781_Phase1_HybridLegalLM_Pretraining.ipynb` | HybridLocalGlobal Transformer (94.76M params, GQA 12/4, Local 256/Global sliding window, BPE 25k) |
| `phase_02_legal_ner/` | `CS781_Phase2_LNER_CharacterBoundary_Calibrated.ipynb` | Phase 1 V1 model fine-tuned to tag every character (the 0.3223 submission); ported to `scripts/phase_02/` |
| `phase_03_rhetorical_role_classification/` | `CS781_Phase3_PEFT_LoRA_LoRMA_BitFit.ipynb` | Phase 1 V1 model with LoRA, LoRMA+ and BitFit adapters, saved without outputs; not the code behind the archived submission |
| `phase_04_judgment_prediction/` | `CS781_Phase4_CJPE_SwiGLU_LoRMA.ipynb` | V4 hybrid model + LoRA, the smallest member of the submitted blend. The submitted model (0.6886) was trained by a script, now `scripts/phase_04/train.py` |
| `phase_05_statute_identification/` | `CS781_Phase5_LSI_Hierarchical_LoRMA.ipynb` | V4 hybrid + SwiGLU-LoRMA statute model, saved without outputs and without a cell that creates the model; not shown to have made a submission (best recorded score 0.3700, an ensemble) |
| `phase_06_judgment_summarization/` | `CS781_Phase6_Summarization_Deep16_KD_MBR.ipynb` | Earlier pipeline: 16-layer V1 student with a consensus (MBR) pick (0.8356 in the author's notes); the archived submission comes from `scripts/phase_06/infer.py` |
| `phase_07_prior_case_retrieval/` | `CS781_Phase7_PCR_Ultimate_Hybrid_Reranker.ipynb` | An earlier BM25 version. The system that scored 0.3739 is `scripts/phase_07/infer.py --method fusion` |

---

## Key Principles
1. **Saved Outputs:** The Phase 1, 2, 6 and 7 notebooks keep their saved outputs; the Phase 3, 4 and 5 notebooks were saved without outputs. Phase 1's saved outputs come from the full-attention (V1) run, Phase 2's are pre-flight smoke tests, and Phases 6 and 7 were run on a local RTX 4060 laptop GPU (their results tables are typed into the code, not computed there).
2. **Running Them:** Written for Kaggle GPUs. The Phase 5, 6 and 7 notebooks can't redo their predictions as saved, because some cells use names that no cell defines ([details](../docs/reproducibility/04_NOTEBOOK_EXECUTION_AUDIT.md)). To rerun a phase, use [`scripts/`](../scripts/README.md).
3. **No Hardcoded Secrets:** Abstracted to standard environment variables.
