# Phase 4: Court Judgment Prediction and Explanation (CJPE): Submissions Archive

- **Best recorded score:** **0.6886** (Submission ID: `1009439`)
- **Baseline Score:** **0.5520** (Submission ID: `1006364`)
- **Improvement Delta:** **+0.1366 (+24.75%)**
- **Evaluation Metric:** Macro-F1 over the two outcomes (allowed, dismissed)
- **Note:** Only `1009439` has an archived prediction file. The descriptions of the other five runs, in the table and in section 3, are as recorded and are not backed by files in this repo.

## 1. Task Description

Predicting whether an appeal was allowed or dismissed from the full text of an Indian court judgment, often many thousands of words long. The submissions predict the outcome only; they include no explanations.

## 2. Chronological Submissions Table

| Submission ID | Date | Score | Status | Model / Technique | Key Insight / Learning |
|:---:|:---:|:---:|:---:|:---|:---|
| [`1006364`](runs/1006364/) | 2026-10-24 18:22 | **0.5520** | Superseded | Chunked baseline with mean pooling (backbone not recorded; earlier records named Legal-RoBERTa, which no notebook or saved output supports) | Initial hierarchical prototype. Simple mean-pooling diluted crucial ratio decidendi statements across uninformative factual paragraphs. |
| [`1007647`](runs/1007647/) | 2026-10-25 16:50 | **0.5735** | Superseded | Soft Prompt Tuning (20 virtual tokens) + LoRMA Adapter with Asymmetric Loss | Prompt tuning guided model attention toward jurisdictional header cues, achieving a strong 0.5735. |
| [`1007658`](runs/1007658/) | 2026-10-25 19:15 | **0.5377** | Superseded | Hierarchical Transformer with standard Cross-Entropy Loss | Standard cross-entropy baseline for hierarchical architecture. |
| [`1007668`](runs/1007668/) | 2026-10-25 21:40 | **0.5464** | Superseded | Hierarchical Transformer with Focal Loss (gamma=2.0) | As recorded: focal loss tended to over-predict reversals. No Phase 4 notebook or script uses it. |
| [`1008160`](runs/1008160/) | 2026-10-26 12:30 | **0.5693** | Superseded | SwiGLU-LoRMA Standalone Model at Epoch 6 | Solid standalone baseline (0.5693). Adding the second stage LoRMA-Plus tuning and rank fusion boosted score to 0.6886. |
| [`1009439`](runs/1009439/) | 2026-10-26 18:53 | **0.6886** | Selected | Hierarchical Local-Global SwiGLU-LoRMA Document Classifier (Rank Super-Ensemble) | The frozen Phase 1 model with SwiGLU-LoRMA adapters reads up to 8 windows of 512 tokens per judgment, and a 2-layer Transformer combines them. Its probabilities are rank-blended with three earlier models; `scripts/phase_04/infer.py blend` rebuilds the submitted file exactly. |

## 3. Architectural Evolution

```
Phase 4 Architectural Evolution:
1. Flat chunked baseline (1006364: 0.5520)
   - Naive mean-pooling over 8 chunks diluted the decisive legal holdings
         │
         ▼
2. Hierarchical Transformer + CE Loss (1007658: 0.5377)
   - Chunk-level self-attention, but majority class dominated gradients
         │
         ▼
3. Hierarchical Transformer + Focal Loss (1007668: 0.5464)
   - Focal loss improved minority class attention, but introduced false reversal predictions
         │
         ▼
4. Soft Prompt Tuning + LoRMA Adapter (1007647: 0.5735)
   - Virtual prefix tokens guided attention toward jurisdictional header cues
         │
         ▼
5. SwiGLU-LoRMA Standalone (1008160: 0.5693)
   - SwiGLU gating mechanism captured non-linear legal concept interactions
         │
         ▼
6. Hierarchical Local-Global SwiGLU-LoRMA Super-Ensemble (1009439: 0.6886) [SELECTED]
   - Up to 8 windows of 512 tokens per judgment; frozen Phase 1 model + SwiGLU-LoRMA adapters
   - 2-layer Transformer over the window vectors; rank blend with three earlier models
```

## 4. Hyperparameter Tuning Narrative

Court judgments are often far longer than the model's 512-token window. The submitted model cuts each judgment into up to 8 windows of 512 tokens, spread from the opening to the final order, encodes each window with the frozen Phase 1 model plus rank-16 SwiGLU-LoRMA adapters, and combines the window vectors with a 2-layer Transformer (6 epochs; best dev macro-F1 0.6956, at epoch 5). Its probabilities were rank-blended with three earlier models (weights 0.85, 0.11, 0.03 and 0.01 and threshold 0.56, all chosen on dev): 0.7008 on dev and 0.6886 on the test set.

## 5. Failure Analysis & What Didn't Work

Initial flat chunk mean-pooling (1006364) treated all document paragraphs equally: procedural opening paragraphs (parties, court location, procedural history) overwhelmed the subtle legal doctrine discussed in a single operative paragraph near the end. Without global cross-chunk attention routing, the model was incapable of linking earlier factual allegations to the judge's final verdict.

