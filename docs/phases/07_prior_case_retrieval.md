# Phase 7: Prior Case Retrieval (PCR)

- **Primary Architecture:** BM25 + shared-citation bonus + rank bonus from two fine-tuned neural retrievers
- **Evaluation Metric:** Micro-F1@7
- **Best recorded score:** **0.3739** (awaiting Codabench screenshot)
- **Baseline Score:** 0.1175 (BM25 run 1039667, settings not archived; Delta: **+0.2564**)
- **Dev Micro-F1@7 (118 queries):** BM25 alone 0.3613, with citations 0.4036, full system 0.4125 (weights tuned on dev)

## Detailed Documentation & Code Pointers

- Main notebook (an earlier BM25 version; the system itself is in [`scripts/phase_07/`](../../scripts/phase_07/)): [`notebooks/phase_07_*/00_BEST_OFFICIAL_IMPLEMENTATION.ipynb`](../../notebooks/)
- Submissions Archive & All Historical Runs: [`submissions/phase_07/`](../../submissions/phase_07/)
- Modular Source Code: [`src/phase_07/`](../../src/phase_07/)
- CLI Scripts: [`scripts/phase_07/`](../../scripts/phase_07/)
