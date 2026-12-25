# Best Official Implementation: Phase 7: Prior Case Retrieval (PCR)

- **Codabench Submission ID:** `1039640`
- **Official Benchmark Score:** `0.3739` (Micro F1@7 across 237 Official Test Queries (Evaluating Top-7 Retrieved Documents))
- **Primary Architecture:** BM25 + shared-citation bonus + rank bonus from two fine-tuned neural retrievers
- **Submission Date:** 2026-11-07 13:52

### Verification and Execution
The notebooks, code and prediction files here are kept as they were found; `config.json` and this page were corrected in December 2026.

**Note:** `scripts/phase_07/infer.py --method fusion` reproduces `prediction.json` exactly (237 of 237 queries, same order). `train_lambdamart_reranker.py` is an experiment that was not used in the submission (LambdaMART scored 0.3646 on dev), and `deploy_ultimate_portal_solution.py` imports modules that are not in this repo.

Files in this directory:
- `CS781_Phase7_PCR_Appendix_Audit_and_Analysis.ipynb`
- `CS781_Phase7_PCR_Ultimate_Hybrid_Reranker.ipynb`
- `config.json`
- `deploy_ultimate_portal_solution.py`
- `fast_vectorized_bm25.py`
- `prediction.json`
- `submission.zip`
- `submission_E6_Hybrid_Reranker.zip`
- `train_lambdamart_reranker.py`
