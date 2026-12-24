# Phase 1: Legal Language Model Pre-Training

- **Primary Architecture:** HybridLegalLM with Grouped-Query Attention and Sliding Window Local/Global Context
- **Evaluation Metric:** BERTScore F1
- **Best recorded score:** **0.8308** (awaiting Codabench screenshot; the archived file matches the prefix-LM variant's predictions)
- **Held-out perplexity (hybrid model):** 21.23 (full attention: 21.59)
- **Baseline Score:** 0.8212 (Delta: **+0.0096**)

## Detailed Documentation & Code Pointers

- Main notebook: [`notebooks/phase_01_*/00_BEST_OFFICIAL_IMPLEMENTATION.ipynb`](../../notebooks/)
- Submissions Archive & All Historical Runs: [`submissions/phase_01/`](../../submissions/phase_01/)
- Modular Source Code: [`src/phase_01/`](../../src/phase_01/)
- CLI Scripts: [`scripts/phase_01/`](../../scripts/phase_01/)
