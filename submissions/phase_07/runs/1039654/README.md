# Submission 1039654 (Phase 7: Prior Case Retrieval (PCR))

- **Submission ID:** `1039654`
- **Phase:** 7
- **Submission Date:** 2026-11-07 11:30
- **Portal Score:** **0.1955**
- **Evaluation Metric:** Micro F1@7
- **Status:** Superseded

## 1. Technical Approach & Architecture
As recorded: a bi-encoder dense retriever (mean-pooled embeddings, cosine similarity); backbone not recorded. Earlier records named Legal-RoBERTa, which no notebook or saved output supports; the Phase 7 audit notebook says every Phase 7 model was built on the in-house Phase 1 models, and the course allows no other pretrained model.

## 2. Hyperparameters
```json
{
  "note": "The values listed here before (a legal-roberta-base backbone, mean pooling, cosine similarity, top 7) did not come from any notebook and were removed."
}
```

## 3. Results & Evaluation
- **Official Score:** `0.1955`
- **Evaluation Harness:** Codabench Standard Execution Environment

## 4. Why Retained / Why Superseded
Captured semantic topic similarity between case facts (0.1955), substantially outperforming BM25 (0.1175).

## 5. Failure Analysis / Critical Findings
Bi-encoders evaluate query and document representations independently without cross-attention token interaction, missing subtle statutory distinctions.

## 6. Notebook & Execution Provenance
Named in the original record, not confirmed: [`notebooks/phase_07_prior_case_retrieval/historical_experiments/CS781_Phase7_PCR_Appendix_Audit_and_Analysis.ipynb`](../../../../notebooks/phase_07_prior_case_retrieval/historical_experiments/CS781_Phase7_PCR_Appendix_Audit_and_Analysis.ipynb)
