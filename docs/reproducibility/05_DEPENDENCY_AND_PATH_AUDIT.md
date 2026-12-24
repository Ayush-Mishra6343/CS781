# Dependency and File Path Audit

**Project:** In-House Legal Intelligence System (CS781 Capstone Project)  
**Student:** Ayush Mishra (Roll Number: 250253)  
**Audit Standard:** Part 7B & 7C Specification (Path Portability & External Resource Requirements)

---

## 1. File Paths

The notebooks have no common path setting: they look for their inputs under `/kaggle/input`, and some also try folders on the computer they were written on. The scripts take every path as a command-line option ([scripts/README.md](../../scripts/README.md)).

---

## 2. Phase-by-Phase External Resource Audit

| Phase | External Dataset Required | External Tokenizer / Config | Required Checkpoints | Output Path Standardized |
|:---:|:---|:---|:---|:---|
| **P1** | Indian Legal Judgments Pretraining Corpus (~105M tokens raw text) | Byte-Level BPE 25k Vocabulary (`bpe_en_25k.json`) | None (Trained from scratch) | `/kaggle/working/cs781_phase1_hybrid/` |
| **P2** | Phase 2 L-NER files from the course's Hugging Face dataset (`Phase_2_LNER/`) | Phase 1 BPE tokenizer (`bpe_en_25k.json`) with character offsets | Phase 1 V1 model (`v1_model.pt`) | `/kaggle/working/cs781_phase2_lner/` |
| **P3** | CL and IT rhetorical-role judgments (the course's `Phase_3_RR` files) | Phase 1 BPE vocabulary (`bpe_en_25k.json`) | Phase 1 V1 model (`v1_model.pt`) | `/kaggle/working/phase3_rr_v1_*/` (notebooks); `checkpoints/phase_03/` (scripts) |
| **P4** | Judgment texts and outcomes (32,305 training, 994 dev and 1,517 test judgments) | Phase 1 BPE vocabulary (`bpe_en_25k.json`) | Phase 1 models | `/kaggle/working/cs781_phase4_cjpe/` |
| **P5** | Statute identification cases (42,750 training, 10,181 dev and 13,019 test; 100 statutes) | Phase 1 BPE vocabulary (`bpe_en_25k.json`) | Phase 1 V1 model (`v1_model.pt`) | `/kaggle/working/cs781_phase5_lsi/` |
| **P6** | Judgments with headnotes (the course's Phase 6 files) | Phase 1 BPE vocabulary (`bpe_en_25k.json`) | Phase 1 V1 and V2 models, and the V2 adapters | `/kaggle/working/cs781_phase6_summarization/` |
| **P7** | Prior Case Retrieval Corpus (Case queries + Document candidates) | BM25 Inverted Index + Dense Embeddings | E1/E4 dual-encoder retriever checkpoints | `/kaggle/working/cs781_phase7_pcr/` |

---

## 3. Dependency Compatibility Matrix

| Package | Minimum Tested Version | Recommended Version | Scope of Usage |
|:---|:---:|:---:|:---|
| `python` | `3.10` | `3.11.x` | Global runtime |
| `torch` | `2.1.0` | `2.2.0+cu121` | Core neural network computation, GQA attention, SwiGLU |
| `transformers` | `4.36.0` | `4.38.2` | Base models, tokenizers, learning rate schedulers |
| `datasets` | `2.16.0` | `2.18.0` | Streaming dataset ingestion and caching |
| `evaluate` | `0.4.1` | `0.4.1` | ROUGE-L, F1, exact match metrics |
| `scikit-learn` | `1.3.0` | `1.4.0` | Micro/Macro-F1, confusion matrices, classification reports |
| `numpy` | `1.24.0` | `1.26.4` | Memory-mapped token arrays, numerical arrays |
| `scipy` | `1.11.0` | `1.12.0` | Distance metrics, ranking metrics (MRR) |
| `rank_bm25` | `0.2.2` | `0.2.2` | Lexical BM25 candidate scoring (Phase 7) |
| `rouge_score` | `0.1.2` | `0.1.2` | Abstractive summarization evaluation (Phase 6) |
| `bert_score` | `0.3.13` | `0.3.13` | Semantic evaluation of generated summaries (Phase 6) |
