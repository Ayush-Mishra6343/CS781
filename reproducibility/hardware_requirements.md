# Hardware Requirements & Compute Budget

**Project:** In-House Legal Intelligence System (CS781 Capstone Project)

---

## Hardware Specifications

| Component | Minimum Specification | Recommended Specification |
|:---|:---|:---|
| **CPU** | 8 cores, x86_64 | 16+ cores (Intel Core i7/i9 or AMD Ryzen 7/9) |
| **RAM** | 16 GB | 32 GB or 64 GB DDR4/DDR5 |
| **GPU** | NVIDIA GPU with $\ge 8$ GB VRAM | NVIDIA RTX 3090 / 4090 / A100 or Kaggle Tesla P100 |
| **CUDA** | CUDA 11.8+ | CUDA 12.1+ |
| **Storage** | 50 GB free SSD space | 150 GB NVMe SSD |

---

## Compute Budget per Phase

- **Phase 1 (Pretraining):** about 7.4 hours on one NVIDIA T4 GPU for 100M tokens (3,731 tokens per second in the saved log; effective batch 32, 1,024-token context).
- **Phase 2 (L-NER):** about 45 minutes on one NVIDIA T4 for 6 epochs (as recorded, not measured again).
- **Phase 3:** about 2 minutes on a laptop GPU (RTX 4060, 8 GB) with `scripts/phase_03/`, most of it computing the frozen V1 sentence vectors once (they are cached); after that each tagger trains in under a minute.
- **Phase 4 (CJPE):** about 10 hours on a laptop RTX 4060 with `scripts/phase_04/train.py` (6 epochs of about 1.7 hours).
- **Phase 5 (LSI):** about 4 hours on a laptop RTX 4060 with `scripts/phase_05/train.py` (4 epochs of about 1 hour).
- **Phase 6 (Summarization):** about 11 minutes on a laptop RTX 4060 to write the 100 test headnotes (4 for the evidence, 7 for the headnotes).
- **Phase 7 (PCR):** BM25 and the citation bonus take about a minute on CPU; about 25 minutes with the two neural retrievers (as recorded, not measured again).
