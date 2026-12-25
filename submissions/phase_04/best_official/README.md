# Best Official Implementation: Phase 4: Court Judgment Prediction and Explanation (CJPE)

- **Codabench Submission ID:** `1009439`
- **Official Benchmark Score:** `0.6886` (macro-F1, allowed vs dismissed; awaiting a Codabench screenshot)
- **Primary Architecture:** Hierarchical Local-Global SwiGLU-LoRMA Document Classifier (Rank Super-Ensemble)
- **Submission Date:** 2026-10-26 18:53

### What is in this folder
- `prediction.json`, `submission.zip`, `swiglu_local_global_experiment_phas.zip`: the submitted predictions for the 1,517 test cases.
- `config.json`: the submitted model's settings and the blend weights.
- `data.py`, `model.py`, `train.py`, `predict.py`, `evaluate.py`, `__init__.py`: the V4 + LoRA pipeline, kept unmodified. This is **not** the code that produced the submission. V4 + LoRA scores 0.597 dev macro-F1 on its own and is the smallest member of the submitted blend (weight 0.01). Its imports (`from src.model import ...`) expect its original folder layout and an entry script that isn't in the repository.
- `CS781_Phase4_CJPE_V2_LoRMA_Plus_Stage2.ipynb`: an earlier V2 LoRMA+ experiment, saved with outputs.
- `swiglu_local_global_experiment_phase_4.ipynb`: a three-cell summary of the submitted model (its adapter class and training history), not its training code.

### Reproduce the submission
The submitted model's code is in [`src/phase_04/`](../../../src/phase_04/) and [`scripts/phase_04/`](../../../scripts/phase_04/), ported from the original training script. `scripts/phase_04/infer.py blend` rebuilds `prediction.json` byte for byte from the four models' saved probabilities; see [`scripts/README.md`](../../../scripts/README.md).
