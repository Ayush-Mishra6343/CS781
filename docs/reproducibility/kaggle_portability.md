# Kaggle Execution and Portability Walkthrough

This guide provides step-by-step instructions for running the phase notebooks on Kaggle's free GPU infrastructure. The main Phase 5, 6 and 7 notebooks can't redo their predictions as saved ([notebook audit](04_NOTEBOOK_EXECUTION_AUDIT.md)); the scripts in [`scripts/`](../../scripts/README.md) cover every phase.

---

## 1. Hardware & Environment Recommendations

| Phase | Task | Recommended Accelerator | RAM |
|:---:|:---|:---:|:---:|
| **Phase 1** | Legal LM Pre-Training | GPU T4 or P100 | 16 GB |
| **Phase 2** | Legal NER | GPU T4 | 16 GB |
| **Phase 3** | Rhetorical Roles | GPU T4 | 16 GB |
| **Phase 4** | Judgment Prediction | GPU T4 or P100 | 16 GB |
| **Phase 5** | Statute Identification | GPU T4 | 16 GB |
| **Phase 6** | Summarization | GPU T4 | 16 GB |
| **Phase 7** | Prior Case Retrieval | GPU T4 or CPU | 16 GB |

Known run times are in [hardware_requirements.md](../../reproducibility/hardware_requirements.md).

---

## 2. Step-by-Step Kaggle Setup

### Step 1: Create a New Kaggle Notebook
1. Go to kaggle.com/code and click **New Notebook**.
2. Under **Notebook Options** (right side pane):
   - **Accelerator:** Select `GPU T4` (or `GPU P100`).
   - **Internet:** Toggle to `On` (required for downloading HuggingFace tokenizers).
   - **Persistence:** Set to `Files only` (recommended).

### Step 2: Upload or Link the Phase Notebook
- In Kaggle, click **File -> Import Notebook**.
- Select the `00_BEST_OFFICIAL_IMPLEMENTATION.ipynb` from the corresponding phase directory in this repository (e.g. `notebooks/phase_01_legal_language_model/00_BEST_OFFICIAL_IMPLEMENTATION.ipynb`).

### Step 3: Attach the Phase Dataset
1. In the right pane, click **+ Add Input**.
2. Search for the CS781 dataset corresponding to your phase or upload the raw JSON files from `data/`.
3. The main Phase 5, 6 and 7 notebooks search `/kaggle/input/` for their files (`find_file()`); in the others, check the paths in the first cells.

### Step 4: Run the cells in order
The notebooks differ in length and layout; the [notebook audit](04_NOTEBOOK_EXECUTION_AUDIT.md) says what each one does as saved.
