# Model Checkpoints Manifest

**Project:** Legal NLP for Indian Court Judgments (CS781 Capstone Project, IIT Kanpur)

---

## Checkpoint Manifest & Storage Overview

Pretrained model checkpoints (up to 1.1 GB each) are archived in external storage to maintain repository health and comply with GitHub file size limits. 

The accompanying [`CHECKPOINT_MANIFEST.csv`](CHECKPOINT_MANIFEST.csv) catalogs all 129 model checkpoints and tokenizer assets with:
- **`checkpoint_name`**: Model filename
- **`phase`**: Project phase (1 to 7)
- **`file_size_mb`**: Verified file size in megabytes
- **`storage_status`**: Indicates whether the file is `Included in Repository` (e.g. `bpe_en_25k.json`) or `External Archive (Local Workstation)`
- **`archive_location`**: Sanitized archival path reference
- **`sha256_checksum`**: Authentically calculated 64-character SHA-256 cryptographic hash

---

## Core Model Summary

| Phase | Model Identifier | Parameter Count | Architecture Summary |
|:---:|:---|:---:|:---|
| **P1** | `HybridLegalLM`: V1 (full attention) and V4 (hybrid) | 94,762,752 each | 12 layers, 768 dim, GQA (12 Q / 4 KV heads); V4 limits 8 of the 12 layers to the last 256 tokens. Phase 1 also trained V2 (encoder-decoder, 95,556,864) and V3 (prefix LM); the archived Phase 1 file is V3's. Later phases build on V1; Phase 4 also on V2 and V4, Phase 6 on V2 |
| **P2** | `V1-CharBoundary-NER` | 94,986,137 + 32 per character in the vocabulary | Phase 1 V1 model, fully fine-tuned, with a character-level tagging head over 25 BIO tags; the trained weights were not kept |
| **P3** | `V1-Context-BiLSTM` (three, voting) | 3,684,877 each, on the frozen V1 model (94,762,752) | 2-layer bidirectional LSTM over one V1 vector per sentence, 13 roles; the three checkpoints (about 15 MB each) are on the author's drive |
| **P4** | `HLG-SwiGLU-LoRMA-CJPE` | 109,146,626 (14,383,874 trained) | Frozen Phase 1 V1 model, SwiGLU-LoRMA adapters, window pooler and 2-layer document Transformer; the saved file holds the pooler and Transformer only (the adapters weren't saved) |
| **P5** | `HLG-SwiGLU-LoRMA-LSI` | 109,416,962 (14,654,210 trained) | Frozen Phase 1 V1 model, SwiGLU-LoRMA adapters, 2-layer cross-window Transformer and one query per statute; the trained weights were not kept |
| **P6** | `V2-Evidence-LoRA` + `HybridLegalLM` | V2 95,556,864 (4,967,424 adapter values trained) + V1 94,762,752 | Phase 1 V2 encoder-decoder with LoRA (rank 32) on all 74 linear layers writes an evidence block; the Phase 1 V1 model, as trained in Phase 1, writes the headnote. The adapters (19 MB) are on the author's drive |
| **P7** | `BM25-RRF-PCR` | N/A (BM25); E1/E4 retrievers are listed in the manifest | Vectorized BM25 with a shared-citation bonus and a rank bonus from two fine-tuned dual-encoder retrievers (no cross-encoder) |
