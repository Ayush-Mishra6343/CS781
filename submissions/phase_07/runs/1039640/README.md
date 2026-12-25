# Submission 1039640 (Phase 7: Prior Case Retrieval (PCR))

- **Submission ID:** `1039640`
- **Phase:** 7
- **Submission Date:** 2026-11-07 13:52
- **Portal Score:** **0.3739**
- **Evaluation Metric:** Micro F1@7
- **Status:** Selected

## 1. Technical Approach & Architecture
BM25 + shared-citation bonus + rank bonus from two fine-tuned neural retrievers

## 2. Hyperparameters
```json
{
  "bm25": "k1=1.8, b=0.75; first and last 2,000 words plus word pairs; top 150 candidates",
  "citation_bonus": "+400 per case citation shared with the candidate's first 25 sentences",
  "neural_rank_bonus": "100 * 0.5 * (1/(20+r1) + 1/(20+r2)); +80 if either rank <= 10; +40 more if <= 5",
  "neural_retrievers": "E1 (Phase 1 full-attention LM + LoRMA) and E4 (Phase 1 hybrid LM + prefix tuning), each a 4 x 256-token chunk dual encoder",
  "cut_off": 7
}
```

## 3. Results & Evaluation
- **Official Score:** `0.3739`
- **Evaluation Harness:** Codabench Standard Execution Environment

## 4. Why Retained / Why Superseded
Highest recorded Phase 7 score (0.3739, awaiting screenshot). `scripts/phase_07/infer.py --method fusion` reproduces the submitted predictions exactly (237 of 237 queries, same order). On the 118 dev queries: BM25 alone 0.3613, with shared citations 0.4036, with the neural rank bonus 0.4125.

## 5. Failure Analysis / Critical Findings
The neural retrievers alone score 0.2223 and 0.1957 on dev, and add only 0.009 on top of BM25 with citations. The bonus weights were tuned on the dev set, so the dev scores are optimistic.

## 6. Notebook & Execution Provenance
`scripts/phase_07/infer.py --method fusion` rebuilds the archived predictions exactly (237 of 237). The notebook named in the original record is an earlier BM25 version: [`notebooks/phase_07_prior_case_retrieval/CS781_Phase7_PCR_Ultimate_Hybrid_Reranker.ipynb`](../../../../notebooks/phase_07_prior_case_retrieval/CS781_Phase7_PCR_Ultimate_Hybrid_Reranker.ipynb)
