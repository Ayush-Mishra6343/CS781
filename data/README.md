# Dataset Documentation & Setup

**Project:** In-House Legal Intelligence System (CS781 Capstone Project)

---

## Legal Corpora Overview

The project relies on public judgments from the Supreme Court of India and High Courts:

1. **Phase 1 (Pretraining):** ~105M tokens of raw Indian court judgments tokenized with custom 25k BPE.
2. **Phase 2 (L-NER):** 70 labelled judgments in two folds (4,120 and 4,273 entities) and 35 test judgments, with exact character spans for 12 labels: appellant, respondent, both sides' counsel, judge, witness, authority, court, statute, precedent, date and case number. See "Phase 2 files" below.
3. **Phase 3:** Corporate-law (CL) and IT-law judgments split into sentences, one of 13 rhetorical roles per sentence: 40 training, 5 dev and 5 test judgments per domain (`CL_train.json` ... `IT_test.json`, `label_vocab.json`). The scripts read them from `data/phase_03/`, flat or in `Train/` and `Test/`.
4. **Phase 4 (CJPE):** Court judgment prediction benchmark comprising 994 balanced development judgments (497 class 0, 497 class 1) and 1,517 blind test judgments, processed via sliding-window tokens (from an initial candidate pool of 2,471 train and 618 validation cases).
5. **Phase 5 (LSI):** 42,750 training, 10,181 dev and 13,019 test judgments, each labelled with the statutes it applies out of 100.
6. **Phase 6 (Summarization):** Long-document judgment texts paired with headnotes and editorial summaries.
7. **Phase 7 (PCR):** 237 test legal queries paired with precedent candidate document pools.

---

## Dataset Acquisition & Kaggle Attachment

Because redistribution of full raw training corpora is restricted by competition guidelines:
1. In Kaggle, attach the official course dataset `cs781-legal-dataset` to `/kaggle/input/`.
2. For local runs, pass your files or folder to each script (see [`scripts/README.md`](../scripts/README.md)). Only the Phase 1 and Phase 7 `train.py` read `CS781_DATA_DIR`:
   ```bash
   export CS781_DATA_DIR="/path/to/downloaded/dataset"
   ```

## Phase 2 files

The Phase 2 data is in the course's gated Hugging Face dataset `Exploration-Lab/CS-781-Capstone`, folder `Phase_2_LNER/` (about 4.4 MB). Accept the dataset's terms on Hugging Face, log in with `hf auth login`, then download it:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('Exploration-Lab/CS-781-Capstone', repo_type='dataset', allow_patterns='Phase_2_LNER/*', local_dir='data/phase_02')"
```

`scripts/phase_02/train.py --data_dir data/phase_02` then finds `fold1-text.json`, `fold1-gold.json`, `fold2-text.json`, `fold2-gold.json`, `labels.txt` and `fold3-text.json` anywhere under that folder. The `data/phase_*/` folders are ignored by git, so the course data is not committed by accident.
