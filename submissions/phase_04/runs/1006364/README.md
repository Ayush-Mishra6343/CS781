# Submission 1006364 (Phase 4: Court Judgment Prediction and Explanation (CJPE))

- **Submission ID:** `1006364`
- **Phase:** 4
- **Submission Date:** 2026-10-24 18:22
- **Portal Score:** **0.5520**
- **Evaluation Metric:** Macro F1
- **Status:** Superseded

## 1. Technical Approach & Architecture
As recorded: a chunked baseline with mean pooling over the chunks. Earlier records named a Legal-RoBERTa backbone, which no notebook or saved output supports; the notebook this record points to fine-tunes the in-house V2 model on 512-token chunks (stride 384) with mean and attention pooling.

## 2. Hyperparameters
```json
{
  "note": "The values listed here before (a legal-roberta-base backbone, 8 chunks of 512 tokens, mean pooling, learning rate 3e-5) did not come from any notebook and were removed."
}
```

## 3. Results & Evaluation
- **Official Score:** `0.5520`
- **Evaluation Harness:** Codabench Standard Execution Environment

## 4. Why Retained / Why Superseded
Initial hierarchical prototype. Simple mean-pooling diluted crucial ratio decidendi statements across uninformative factual paragraphs.

## 5. Failure Analysis / Critical Findings
Mean-pooling across chunks failed to weight decisive legal holding sentences over narrative background.

## 6. Notebook & Execution Provenance
Named in the original record, not confirmed: [`notebooks/phase_04_judgment_prediction/historical_experiments/CS781_Phase4_CJPE_V2_LoRMA_Plus_Stage2.ipynb`](../../../../notebooks/phase_04_judgment_prediction/historical_experiments/CS781_Phase4_CJPE_V2_LoRMA_Plus_Stage2.ipynb)
