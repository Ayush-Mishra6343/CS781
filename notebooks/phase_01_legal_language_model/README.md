# Phase 1: In-House Legal Language Model Pre-Training

**Task Description:** Pre-training autoregressive Legal LLM from scratch with a custom 25k-token byte-level BPE vocabulary, GQA, and local/global sliding window attention.

- **Official Benchmark Score:** `0.8308` (BERTScore F1; awaiting Codabench screenshot). Held-out perplexity of the hybrid model: 21.23.
- **Saved outputs:** the cells' saved outputs come from the full-attention (V1) run (perplexity 21.59), not the hybrid run.
- **Primary Notebook:** [`00_BEST_OFFICIAL_IMPLEMENTATION.ipynb`](00_BEST_OFFICIAL_IMPLEMENTATION.ipynb) (Identical to [`CS781_Phase1_HybridLegalLM_Pretraining.ipynb`](CS781_Phase1_HybridLegalLM_Pretraining.ipynb))
- **Historical Experiments:** [`historical_experiments/`](historical_experiments/) (7 notebooks preserved)

---

## Running it

- **Where:** a Kaggle GPU. The notebook looks for the tokenizer file `bpe_en_25k.json` under `/kaggle/input`, so attach it as a dataset (it is in [`checkpoints/`](../../checkpoints/)), and it reads the corpus from the course's gated Hugging Face dataset.
- **How long:** about 7.4 hours on one T4 for the 100M training tokens.
- **As saved:** it was not run end to end for the hybrid model. The cell that creates that model stopped with an error (`tokenizer` is not defined), and 7 of the 45 code cells were never run ([notebook audit](../../docs/reproducibility/04_NOTEBOOK_EXECUTION_AUDIT.md)).
- **To use the trained models:** `scripts/phase_01/` loads them, measures perplexity and writes text ([scripts/README.md](../../scripts/README.md)).

---

## Historical Experiments Preserved in this Phase

- [`CS781_Assignment3_Final_Run.ipynb`](historical_experiments/CS781_Assignment3_Final_Run.ipynb)
- [`CS781_Assignment_3_FinalTrainReady.ipynb`](historical_experiments/CS781_Assignment_3_FinalTrainReady.ipynb)
- [`CS781_Phase1_A1_BPE_Tokenizer.ipynb`](historical_experiments/CS781_Phase1_A1_BPE_Tokenizer.ipynb)
- [`CS781_Phase1_Pretraining_V1_Decoder.ipynb`](historical_experiments/CS781_Phase1_Pretraining_V1_Decoder.ipynb)
- [`v1.ipynb`](historical_experiments/v1.ipynb)
- [`v2.ipynb`](historical_experiments/v2.ipynb)
- [`v4.ipynb`](historical_experiments/v4.ipynb)
