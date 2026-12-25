# Submission 1009439 (Phase 4: Court Judgment Prediction and Explanation (CJPE))

- **Submission ID:** `1009439`
- **Phase:** 4
- **Submission Date:** 2026-10-26 18:53
- **Portal Score:** **0.6886**
- **Evaluation Metric:** Macro F1
- **Status:** Selected

## 1. Technical Approach & Architecture
Hierarchical Local-Global SwiGLU-LoRMA Document Classifier (Rank Super-Ensemble)

## 2. Hyperparameters
```json
{
  "window_tokens": 512,
  "window_stride": 384,
  "max_windows": 8,
  "hidden_dim": 768,
  "document_transformer_layers": 2,
  "adapter": "SwiGLU-LoRMA, rank 16, alpha 32, on the q/k/v/output projections of the frozen Phase 1 model",
  "lr": 0.00025,
  "epochs": 6,
  "ensemble_method": "rank blend: 0.85 HLG + 0.11 V2-improved + 0.03 V1-adapter + 0.01 V4-LoRA, threshold 0.56"
}
```

## 3. Results & Evaluation
- **Official Score:** `0.6886`
- **Evaluation Harness:** Codabench Standard Execution Environment

## 4. Why Retained / Why Superseded
Highest recorded Phase 4 score (0.6886, awaiting screenshot). `scripts/phase_04/infer.py blend` rebuilds the submitted predictions exactly (1,517 of 1,517 cases, byte-identical file). Dev macro-F1: 0.7008 for the blend, 0.6956 for the HLG model alone.

## 5. Failure Analysis / Critical Findings
The blend weights and threshold were chosen on dev, so 0.7008 is optimistic. The original checkpoint left out the adapter weights, so the test probabilities came from the epoch-6 adapters with the epoch-5 head, and the standalone model can't be rebuilt from the saved files.

## 6. Notebook & Execution Provenance
Trained by a standalone script that is not in the repository. [`scripts/phase_04/train.py`](../../../../scripts/phase_04/train.py) is a port of it; `scripts/phase_04/infer.py blend` rebuilds the predictions.
