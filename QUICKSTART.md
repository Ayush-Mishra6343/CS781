# Quickstart Guide

This guide describes how to set up the environment, run unit tests, and execute research notebooks and scripts.

---

## 1. Local Environment Setup

```bash
# Clone the repository
git clone https://github.com/Ayush-Mishra6343/CS781.git
cd CS781

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
pip install -e .
```

---

## 2. Running Unit Tests

```bash
# Run all unit tests
python -m unittest discover tests/
```

---

## 3. Running Notebooks on Kaggle

The primary experiment notebooks in `notebooks/` were designed to run on Kaggle GPU environments:
1. Open Kaggle and create a new notebook.
2. In the right sidebar, select a **GPU P100** or **GPU T4 x2** accelerator.
3. Import the relevant notebook from `notebooks/`.
4. Run the cells in order. The main Phase 5, 6 and 7 notebooks can't redo their predictions as saved; use `scripts/` for those.

---

## 4. Standalone CLI Entrypoints

The scripts under `scripts/` cover all seven phases; [`scripts/README.md`](scripts/README.md) lists them. Data and checkpoints are not in the repository; see [Run it](README.md#run-it) in the README.
```bash
# Phase 7: rank the dev candidates, then score the ranking (Micro-F1@7)
python scripts/phase_07/infer.py --queries dev.json --candidates dev_candidates.json --method citations --output_file pred.json
python scripts/phase_07/evaluate.py --prediction_file pred.json --qrels_file dev.json

# Phase 1: held-out perplexity of a trained checkpoint, then one continuation
python scripts/phase_01/evaluate.py --checkpoint hybrid_model.pt --val_tokens val_tokens.bin
python scripts/phase_01/infer.py --checkpoint hybrid_model.pt --prompt "The appellant was convicted under Section 302 of the Indian Penal Code and"

# Phase 1: a short training run from tokenized data
python scripts/phase_01/train.py --config configs/phase_01/config.json --data_dir path/to/folder_with_train_tokens --steps 100
```
