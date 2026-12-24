# In-House Legal Intelligence System: Technical Architecture Overview

**Author:** Ayush Mishra (Roll Number: 250253)  
**Institution:** Indian Institute of Technology Kanpur  
**Course:** CS781: Deep Learning for Natural Language Processing (Capstone Project)  

---

## 1. System Philosophy & Objectives

Legal text presents unique structural and linguistic challenges:
1. **Extreme Document Length:** Supreme Court and High Court judgments usually run to thousands of words, and some exceed 10,000, far surpassing standard transformer context windows (512 tokens).
2. **Specialized Terminology:** Complex statutory citations, Latin maxims (*mens rea*, *suo motu*, *certiorari*), and jurisdictional shorthand.
3. **Severe Class Imbalance:** Statutory provisions and rhetorical arguments follow extreme power-law distributions.
4. **Discourse Hierarchy:** Legal judgments follow rigid discourse structures (Factual Background -> Procedural History -> Contentions -> Statutory Provisions -> Ratio Decidendi -> Operative Order).

The **In-House Legal Intelligence System** addresses these challenges via a modular, seven-phase end-to-end NLP architecture:

```
[Raw Legal Judgments & Statutes]
               │
               ▼
┌─────────────────────────────────────────────────────────┐
│ Phase 1: Domain-Specific Pre-Training                  │
│ • Custom Indian Legal BPE Tokenizer (25,000 tokens)     │
│ • HybridLegalLM: 12 Layers, 768 Dim, GQA (12/4)         │
│ • Local window (256) + global layers [0,4,8,11]         │
└──────────────────────────┬──────────────────────────────┘
                           │
         ┌─────────────────┴──────────────────┐
         ▼                                    ▼
┌─────────────────────────────┐  ┌─────────────────────────────┐
│ Phase 2: Structured Entity  │  │ Phase 3: Rhetorical Roles   │
│ Extraction (L-NER)          │  │ Prediction (RR)             │
│ • Phase 1 V1, fully tuned   │  │ • Frozen V1 sentence vectors│
│ • Tags every character      │  │ • BiLSTM reads the judgment │
│ • 12 labels, exact spans    │  │ • 3-tagger vote, 13 roles   │
│ • Strict macro-F1: 0.3223   │  │ • Best tagger F1: 0.4311    │
└──────────────┬──────────────┘  └──────────────┬──────────────┘
               │                                │
               └────────────────┬───────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────┐
│ Phase 4: Court Judgment Prediction & Explanation (CJPE) │
│ • Up to 8 windows of 512 tokens per judgment            │
│ • Frozen Phase 1 model + SwiGLU-LoRMA adapters          │
│ • Rank Super-Ensemble Prediction (Macro-F1: 0.6886)     │
└──────────────────────────┬──────────────────────────────┘
                           │
         ┌─────────────────┴──────────────────┐
         ▼                                    ▼
┌─────────────────────────────┐  ┌─────────────────────────────┐
│ Phase 5: Legal Statute      │  │ Phase 6: Judgment           │
│ Identification (LSI)        │  │ Summarization               │
│ • 100 statutes, multi-label │  │ • V2 + LoRA: evidence block │
│ • V1 model: dev 0.2212      │  │ • Phase 1 V1: headnote      │
│ • Ensemble (code not kept)  │  │ • Greedy, then clean-up     │
│ • Test macro-F1: 0.3700     │  │ • BERTScore F1: 0.8223 val  │
└─────────────────────────────┘  └──────────────┬──────────────┘
                                                │
                                                ▼
┌─────────────────────────────────────────────────────────┐
│ Phase 7: Prior Case Retrieval (PCR)                     │
│ • Okapi BM25 first stage (top 150 candidates)           │
│ • +400 bonus per case citation shared with the query    │
│ • Rank bonus from two fine-tuned neural retrievers      │
│ • Micro-F1@7: test 0.3739; dev 0.4125 (BM25 0.3613)     │
└─────────────────────────────────────────────────────────┘
```

---

## 2. Core Architectural Design Patterns

### Pattern A: Grouped-Query Attention (GQA) & Sliding Window Local/Global Attention
- **Question:** Can most layers work with a short context?
- **Solution:** Grouped-Query Attention partitions 12 query heads across 4 key/value heads, reducing KV cache footprint by 66%. 8 of the 12 layers see only the last 256 tokens, through a mask; layers 0, 4, 8 and 11 see the whole context. Held-out perplexity is 21.23, against 21.59 with full attention in every layer. The mask does not reduce computation.

### Pattern B: Parameter-Efficient Fine-Tuning (PEFT) and frozen features
- **Problem:** The task data are small (40 training judgments per domain in Phase 3), and the course asks for several adaptation methods (LoRA, LoRMA, distillation) on the Phase 1 models.
- **What was tried in Phase 3:** LoRA, LoRMA+ (multiplicative) and BitFit adapters on V1 and V2; LoRA, rsLoRA and LoRMA+ on V3; distillation on V2 and V3; and a frozen V1 model with a small BiLSTM tagger on top.
- **Result:** The best identified Phase 3 score came from the frozen model with the tagger (0.4311). On V2, LoRMA+ (dev 0.3696) edged LoRA (0.3661), with distillation (0.3255) and BitFit (0.2790) behind. The highest recorded score (0.4337) can't be tied to a notebook.

### Pattern C: Hierarchical Local-Global Chunking with SwiGLU Gating
- **Problem:** Legal judgments cannot fit in standard 512-token transformer windows. Truncation discards the verdict and ratio decidendi located at the end.
- **Solution:** Split each document into up to 8 windows of 512 tokens. The frozen Phase 1 model with SwiGLU-LoRMA adapters reads each window, and a pooler turns it into one vector. A 2-layer Transformer then reads all window vectors together and classifies the document.

### Pattern D: Two-stage generation with an evidence block
- **Problem:** A judgment (median 3,172 words) is far longer than V2's 512-token or V1's 1,024-token window.
- **Solution:** V2 with LoRA adapters drafts a summary from the judgment's opening and closing sentences, and fixed rules file it under nine headings (three of them hold the same sentence for every judgment). The Phase 1 V1 model then writes the headnote from the packed judgment and that evidence, greedily with a repetition penalty. Consensus (MBR) picks among candidates were tried earlier (0.8356 on the portal) and are not in the archived pipeline.

### Pattern E: BM25 Retrieval with Citation and Neural Rank Bonuses
- **Problem:** Pure lexical retrieval (BM25) fails when judges cite synonymous concepts; pure dense bi-encoders fail when specific statutory section citations must be matched exactly.
- **Solution:** One scoring pass per query:
  - BM25 (k1=1.8, b=0.75) over the first and last 2,000 words of each judgment plus word pairs keeps the top 150 candidates.
  - Each case citation the query shares with a candidate's first 25 sentences adds 400.
  - Two dual-encoder retrievers fine-tuned from the Phase 1 language models add a bonus when either ranks the candidate highly.
  - The top 7 are submitted: 0.4125 Micro-F1@7 on dev (BM25 alone 0.3613; weights tuned on dev) and 0.3739 on the test set.
