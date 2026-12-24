# Methodology and Technical Limitations

**Project:** In-House Legal Intelligence System (CS781 Capstone Project)  
**Student:** Ayush Mishra (Roll Number: 250253)  
**Institution:** Indian Institute of Technology Kanpur

---

## 1. Research Methodology Across Phases

### Phase 1: Domain-Specific Language Modeling
- **Motivation:** Generic language models lack domain-specific syntactic understanding of Indian statutory structures, citation patterns, and archaic legal phraseology.
- **Engineering Decision:** Pretrained a 94.76M parameter model from scratch on 100M tokens of Indian Supreme Court decisions using Grouped-Query Attention (GQA factor 3) and hybrid local-global sliding window attention.
- **Finding:** GQA delivered a $2.8\times$ speedup during autoregressive KV-cache decoding (not re-measured here). On 5M held-out tokens the hybrid model reaches validation perplexity 21.23; the same model with full attention in every layer reaches 21.59.

### Phase 2: Calibrated Strict-Span Named Entity Recognition
- **Motivation:** Phase 2 is scored on exact character spans, and an entity edge often falls inside a BPE token ("1956)," can be one token), so one tag per token can't mark it exactly.
- **Engineering Decision:** Tag every character. A small head over the fully fine-tuned Phase 1 V1 model combines each character's embedding, its token's hidden state and its position in the token; one score bias per label is then tuned on 7 validation judgments.
- **Finding:** This scored 0.3223 strict macro-F1 on the test set, the best Phase 2 result; the best token-level submission (a five-fold ensemble) scored 0.3092. 10% of the submitted spans are a single character, which a minimum span length would remove. The submitted model's validation scores were not saved.

### Phase 3: Rhetorical Role Prediction
- **Motivation:** A sentence's role often depends on its neighbours (an argument follows "Counsel submitted that"), and the course asks whether context helps.
- **Engineering Decision:** Freeze the Phase 1 V1 model, turn each sentence into one vector, and let a 2-layer bidirectional LSTM read the whole judgment; three such taggers vote. LoRA, LoRMA+, BitFit and distillation were tried in separate notebooks on V1, V2 and V3.
- **Finding:** Context raised dev macro-F1 from about 0.30 (each sentence classified alone: 0.3038 and 0.2952 in two notebooks) to 0.3671. Dev gains didn't carry over to the leaderboard: the continued tagger gained 0.044 on dev but lost 0.003 on the test set, and the vote (most likely 0.4292) scored below its best member (0.4311). The highest recorded score, 0.4337, can't be tied to a notebook.

### Phase 4: Court Judgment Prediction and Explanation
- **Motivation:** Indian judgments average 4,500+ tokens, exceeding standard 512-token transformer context limits.
- **Engineering Decision:** Developed a Hierarchical Local-Global SwiGLU-LoRMA architecture where the embeddings of up to eight 512-token windows are processed by a global document transformer.
- **Finding:** Outperformed 3-region heuristics. Dev macro-F1 0.6956 for the model alone (best epoch) and 0.7008 for the rank blend of four models (weights chosen on dev); the blend's recorded Codabench test score is 0.6886.

### Phase 5: Multi-Label Legal Statute Identification
- **Motivation:** A judgment usually applies several statutes at once (3.70 of 100 on average in training).
- **Engineering Decision:** One learned query per statute over the frozen Phase 1 V1 model with SwiGLU-LoRMA adapters and up to 4 windows of 512 tokens (dev macro-F1 0.2212); later V2, V3 and V4 variants and an ensemble.
- **Finding:** Models that score each statute with its own query predicted far too many statutes (9 to 10.5 per case), which kept precision low; the V3 model with one shared head was the best single model (0.3097). The submitted ensemble scored 0.3700, but how it was built was not kept.

### Phase 6: Two-stage headnote generation
- **Motivation:** Judgments run to thousands of words, far past the models' input windows.
- **Engineering Decision:** V2 with LoRA adapters writes an evidence block from the judgment's opening and closing sentences; the Phase 1 V1 model writes the headnote from the judgment and the evidence.
- **Finding:** The V1 fine-tune meant for stage 2 saved an empty adapter file, so the archived headnotes come from V1 as trained in Phase 1 (BERTScore F1 0.8223 on the first 100 of the 701 validation judgments). The highest recorded test score, BERTScore F1 0.8363, probably belongs to another upload; the best identified one scored 0.8362.

### Phase 7: Prior Case Retrieval Multi-Stage Reranking
- **Motivation:** Lexical keyword search (BM25) fails on semantic synonymy, while dense neural retrieval misses exact statutory article numbers.
- **Engineering Decision:** BM25 retrieval of the top 150 candidates, a +400 bonus for each case citation the query shares with a candidate, and a rank bonus from two dual-encoder retrievers fine-tuned from the Phase 1 language models. There is no cross-encoder or rank-fusion stage.
- **Finding:** On the 118 dev queries, Micro-F1@7 rises from 0.3613 (BM25) to 0.4036 with citations and 0.4125 with the neural bonus (MRR 0.8463); the weights were tuned on dev. Official test score: 0.3739 Micro-F1@7.

---

## 2. Technical Limitations & Future Work

1. **GPU Memory Ceiling:** The Phase 4 model reads at most 8 windows of 512 tokens ($8 \times 512 = 4,096$ tokens) per judgment, which keeps training within an 8 GB laptop GPU (5.6 GB peak at 4 cases per step). Longer judgments are sampled, not read in full.
2. **Class Imbalance in Statutes:** Rare penal provisions (< 20 occurrences in training corpus) suffer from lower recall compared to ubiquitous sections (e.g., IPC Section 302 or Section 34).
3. **External Dependencies:** Offline reproduction requires pre-downloaded token caches and checkpoints.
