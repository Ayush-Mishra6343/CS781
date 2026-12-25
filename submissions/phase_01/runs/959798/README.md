# Submission 959798 (Phase 1: Legal Language Model Pre-Training)

- **Submission ID:** `959798`
- **Phase:** 1
- **Submission Date:** 2026-10-04 13:24
- **Portal Score:** **0.8308**
- **Evaluation Metric:** BERTScore F1
- **Status:** Selected

## 1. Technical Approach & Architecture
HybridLegalLM (94.76M params, GQA 12/4, Sliding Window Local 256 + Global [0,4,8,11])

## 2. Hyperparameters
```json
{
  "layers": 12,
  "hidden_dim": 768,
  "q_heads": 12,
  "kv_heads": 4,
  "vocab_size": 25000,
  "lr": 0.0003,
  "weight_decay": 0.1,
  "batch_size": 32,
  "max_seq_len": 1024,
  "local_window": 256,
  "global_layers": [
    0,
    4,
    8,
    11
  ]
}
```

## 3. Results & Evaluation
- **Official Score:** `0.8308`
- **Evaluation Harness:** Codabench Standard Execution Environment

## 4. Why Retained / Why Superseded
Highest recorded Phase 1 score (0.8308, awaiting screenshot). The hybrid model's held-out perplexity is 21.23 (the full-attention model's is 21.59). The archived prediction file is byte-identical to the prefix-LM (V3) predictions, so which model earned 0.8308 is still being confirmed.

## 5. Failure Analysis / Critical Findings
Pure global attention runs suffered quadratic memory scaling and lower throughput on 1024-token contexts.

## 6. Notebook & Execution Provenance
Named in the original record, not confirmed: [`notebooks/phase_01_legal_language_model/CS781_Phase1_HybridLegalLM_Pretraining.ipynb`](../../../../notebooks/phase_01_legal_language_model/CS781_Phase1_HybridLegalLM_Pretraining.ipynb)
