# Phase 5: Legal Statute Identification: Submissions Archive

**Task:** for each Supreme Court judgment (names, acts and section numbers masked), predict which of 100 statutes it applies. A case usually has several: 3.70 on average in training, 3.92 on dev. **Metric:** macro-F1 over the 100 statutes, so a rare statute counts as much as a common one.

- **Best recorded score:** **0.3700**, submission `1016342`, an ensemble (as recorded; awaiting the Codabench screenshot)
- **What the repository can rerun:** the V1 HLG-SwiGLU-LoRMA model in `scripts/phase_05/`; the original run reached dev macro-F1 0.2212

## Submissions

| Submission ID | Recorded date | Score | Status | Model | Note |
|:---:|:---:|:---:|:---:|:---|:---|
| [`1011971`](runs/1011971/) | 2026-10-27 14:10 | 0.2356 | Superseded | V4 hybrid, one query per statute | 10.50 statutes predicted per test case |
| [`1011978`](runs/1011978/) | 2026-10-27 16:30 | 0.2244 | Superseded | V1 HLG-SwiGLU-LoRMA baseline | Rerun by `scripts/phase_05/` |
| [`1012531`](runs/1012531/) | 2026-10-27 22:15 | 0.3097 | Superseded | V3 AdaLoRA, one shared head | Best single model: 7.29 statutes per test case |
| [`1013809`](runs/1013809/) | 2026-10-28 09:40 | 0.2293 | Superseded | V2 encoder, partly fine-tuned | Decoder layers dropped |
| [`1014073`](runs/1014073/) | 2026-10-28 14:15 | 0.3211 | Superseded | Not identified | |
| [`1016342`](runs/1016342/) | 2026-10-28 20:53 | **0.3700** | Selected | Ensemble | Members and code not kept; can't be rebuilt |

IDs, dates and scores are as recorded and await the Codabench screenshots. The author's notes written at 00:40 on 28 October already list the 0.2293 score, so at least that recorded date is wrong. The same notes list a V1 "Star" model at 0.2414, whose submission ID isn't recorded.

## What the scores show

- The V1 and V4 models give each statute its own query and predicted far too many statutes: about 9 to 10.5 per case against 3.70 true ones, so precision and macro-F1 stayed low.
- The V3 model scores all statutes through one shared head, predicted fewer (7.29 per case) and was the best single model (0.3097).
- The ensemble reached 0.3700, but which models it combined, and how, was not kept.

## Correction

Earlier records described the Phase 5 runs as BM25, TF-IDF, DeBERTa-v3 and Legal-BERT models, and the winner as a step-zero SwiGLU-LoRMA model with a BM25/TF-IDF reranker and an InLegalBERT member. No notebook or file in the repository contains any of those models, and the course requires every model to start from one of the four Phase 1 models. The model descriptions above follow the author's notes from 28 October 2026.
