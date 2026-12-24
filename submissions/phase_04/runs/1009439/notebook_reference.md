# Notebook Execution Provenance for Run 1009439

- **Target Notebook:** none. The model was trained by a standalone script.
- **Execution Timestamp:** 2026-10-26 18:53
- **Target Output Metric:** 0.6886 (Macro F1)

### Execution Details
No notebook in this repository contains the submitted model's code; the original training script is not in the repository. [`scripts/phase_04/train.py`](../../../../scripts/phase_04/train.py) is a port of it, with the model in [`src/phase_04/hlg_model.py`](../../../../src/phase_04/hlg_model.py). `scripts/phase_04/infer.py blend` rebuilds the submitted predictions exactly from the four models' saved probabilities.

The phase notebook, `CS781_Phase4_CJPE_SwiGLU_LoRMA.ipynb`, trains the V4 hybrid model with LoRA, the smallest member of the blend (weight 0.01).
