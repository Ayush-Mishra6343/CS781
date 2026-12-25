# Phase 7: Prior Case Retrieval (PCR): Submissions Archive

- **Best recorded score:** **0.3739** (Submission ID: `1039640`)
- **Baseline Score:** **0.1175** (Submission ID: `1039667`)
- **Improvement Delta:** **+0.2564 (+218.21%)**
- **Evaluation Metric:** Micro F1@7 across 237 Official Test Queries (Evaluating Top-7 Retrieved Documents)
- **Note:** Scores await Codabench screenshots. Only `1039640` has an archived prediction file; the other runs' descriptions are not backed by files in this repo, and the settings of BM25 run `1039667` were not kept. BM25 with the final settings scores 0.3613 on the 118 dev queries.

## 1. Task Description

Retrieval of relevant prior precedents from a massive Indian Supreme Court and High Court corpus given a new target case query, evaluated under strict top-7 cutoff constraints.

## 2. Chronological Submissions Table

| Submission ID | Date | Score | Status | Model / Technique | Key Insight / Learning |
|:---:|:---:|:---:|:---:|:---|:---|
| [`1039646`](runs/1039646/) | 2026-11-07 09:15 | **0.1742** | Superseded | TF-IDF N-Gram Retrieval Baseline with Cosine Similarity | Stronger than vanilla BM25 due to legal n-gram phrase matching (0.1742 vs 0.1175). |
| [`1039654`](runs/1039654/) | 2026-11-07 11:30 | **0.1955** | Superseded | Bi-encoder dense retriever (mean-pooled embeddings, cosine similarity; backbone not recorded) | Captured semantic topic similarity between case facts (0.1955), substantially outperforming BM25 (0.1175). |
| [`1039658`](runs/1039658/) | 2026-11-07 12:45 | **0.1305** | Superseded | Bi-Encoder Dense Retriever trained with BM25 Hard Negatives | Trained to discriminate confusing legal documents retrieved by BM25. Over-penalized relevant documents sharing incidental terminology. |
| [`1039667`](runs/1039667/) | 2026-11-07 13:10 | **0.1175** | Superseded | Okapi BM25 Pure Lexical Baseline | Standard information retrieval baseline. Establishes the floor for lexical matching in legal case law. |
| [`1039640`](runs/1039640/) | 2026-11-07 13:52 | **0.3739** | Selected | BM25 + shared-citation bonus + rank bonus from two fine-tuned neural retrievers | Highest recorded Phase 7 score (0.3739, awaiting screenshot). `scripts/phase_07/infer.py --method fusion` reproduces the submitted predictions exactly (237 of 237 queries, same order). On the 118 dev queries: BM25 alone 0.3613, with shared citations 0.4036, with the neural rank bonus 0.4125. |

Earlier records named Legal-RoBERTa as the backbone of 1039654 and 1039658. No notebook or saved output supports that: the Phase 7 audit notebook says every Phase 7 model was built on the in-house Phase 1 models, and the course allows no other pretrained model.

## 3. Architectural Evolution

```
Phase 7 Architectural Evolution:
1. Okapi BM25 Lexical Baseline (1039667: 0.1175)
   - Severe vocabulary mismatch between precedent descriptions and query cases
         │
         ▼
2. BM25 with Hard Negatives Bi-Encoder (1039658: 0.1305)
   - Over-penalized subtle relevant documents sharing incidental terminology
         │
         ▼
3. TF-IDF N-Gram Baseline (1039646: 0.1742)
   - Captured fixed statutory n-gram legal formulas better than BM25
         │
         ▼
4. Bi-Encoder Semantic Dense Retriever (1039654: 0.1955)
   - Mean-pooled embeddings captured semantic legal facts (backbone not recorded)
         │
         ▼
5. BM25 + citation bonus + neural rank bonus (1039640: 0.3739) [SELECTED]
   - BM25 (k1=1.8, b=0.75) over the first and last 2,000 words plus word pairs; top 150 candidates
   - +400 for each case citation the query shares with the candidate
   - Rank bonus when either of two fine-tuned neural retrievers ranks the candidate highly
   - Dev Micro-F1@7: BM25 0.3613, + citations 0.4036, + neural bonus 0.4125
```

## 4. Hyperparameter Tuning Narrative

Phase 7 scores exactly 7 predictions per query. The submitted pipeline, which `scripts/phase_07/infer.py --method fusion` reproduces exactly: BM25 (`fast_vectorized_bm25.py`, k1=1.8, b=0.75) over the first and last 2,000 words of each judgment plus word pairs keeps the top 150 candidates. Each case citation the query shares with a candidate's first 25 sentences adds 400. Two dual-encoder retrievers fine-tuned from the Phase 1 language models (E1: full-attention model with LoRMA adapters; E4: hybrid model with prefix tuning; each embeds a judgment as four 256-token chunks) add 100 x 0.5 x (1/(20+r1) + 1/(20+r2)), plus 80 if either ranks the candidate in its top 10 and 40 more if in its top 5. These weights were tuned on the dev set. The submission has no cross-encoder or LambdaMART stage; a LambdaMART reranker was tried and scored 0.3646 on dev.

## 5. Failure Analysis & What Didn't Work

Pure BM25 (1039667: 0.1175) suffered from legal vocabulary divergence—judges describing the exact same legal principle (e.g. 'mens rea in abetment of suicide') using entirely distinct vocabulary. Pure dense bi-encoders (1039654: 0.1955) lacked cross-attention and failed to distinguish cases citing Section 302 IPC (Murder) from Section 304 IPC (Culpable Homicide). In the final system, shared citations did most of the work: they lift BM25 from 0.3613 to 0.4036 on dev, while the two neural retrievers alone score 0.2223 and 0.1957 and add 0.009 on top.

