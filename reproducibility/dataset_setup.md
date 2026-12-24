# Dataset Setup Guide

This document describes how to obtain and configure dataset splits for each phase.

---

## Accessing Datasets
The course data is on Hugging Face as [`Exploration-Lab/CS-781-Capstone`](https://huggingface.co/datasets/Exploration-Lab/CS-781-Capstone). Access is gated: open the dataset page, accept the terms, then run `huggingface-cli login`. Each phase has its own folder (`Phase_1_Pretraining/` to `Phase_7_PCR/`):

```python
from huggingface_hub import hf_hub_download
path = hf_hub_download("Exploration-Lab/CS-781-Capstone", "Phase_7_PCR/Dev/dev.json", repo_type="dataset")
```

For offline runs, pass your files or folder to each script (see [`scripts/README.md`](../scripts/README.md)). Only the Phase 1 and Phase 7 `train.py` read `CS781_DATA_DIR`:
```bash
export CS781_DATA_DIR="/path/to/data"
```
