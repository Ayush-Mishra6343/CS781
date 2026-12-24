# Phase 7 notebooks: prior case retrieval

**Task:** for each query judgment, pick the 7 candidate judgments it most likely relies on, scored by micro-F1@7. To run the system, use `scripts/phase_07/` (see the [main README](../../README.md#run-it)). The notebooks here are kept as a record.

## Main notebook

`00_BEST_OFFICIAL_IMPLEMENTATION.ipynb` (identical to `CS781_Phase7_PCR_Ultimate_Hybrid_Reranker.ipynb`) loads the data, works out the best score possible with 7 picks (0.6181 on dev), defines the encoder and BM25 classes, and prints a results table whose numbers are typed into the code. Its last cell ranks with BM25 only and calls `tokenize`, which no cell defines, so as saved it stops there. The saved outputs come from a run on a laptop RTX 4060 before that cell was edited.

The system that scored 0.3739 (BM25, a bonus for shared case citations and a rank bonus from two neural retrievers) is `scripts/phase_07/infer.py --method fusion`, which rebuilds the archived predictions exactly.

## Historical experiments (saved without outputs)

| Notebook | What it is |
|:---|:---|
| `historical_experiments/CS781_Phase7_PCR_Appendix_Audit_and_Analysis.ipynb` | Works out the 7-pick ceiling, scores saved predictions of the six experiments (E1 to E6) and shows the report's appendix figures. |
