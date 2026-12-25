"""Phase 01: language model evaluation.

Two modes:

1. Perplexity (needs a checkpoint and the cached validation tokens):
       python scripts/phase_01/evaluate.py --checkpoint path/to/hybrid_model.pt \
           --val_tokens path/to/val_tokens.bin
   Uses the notebook's protocol: non-overlapping 1,024-token blocks, batch 4,
   incomplete last batch dropped, loss averaged over every predicted token.

2. Word overlap of generated continuations against references:
       python scripts/phase_01/evaluate.py --prediction_file prediction.json \
           --ground_truth_file references.json
   Reports the share of words that match the reference at the same position.
   This is a rough local check, not the Codabench metric.
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)


def _resolve(path):
    if path and not os.path.exists(path) and os.path.exists(os.path.join(REPO, path)):
        return os.path.join(REPO, path)
    return path


def _text(value):
    return value.get("text", "") if isinstance(value, dict) else str(value)


@torch.no_grad()
def perplexity(checkpoint, val_tokens, block_size=1024, batch_size=4, max_blocks=None, device="cpu"):
    """Average next-token loss and perplexity of a checkpoint on a uint32 token file, in 1,024-token blocks as the notebook scored it."""
    from src.phase_01.model import load_checkpoint

    model, cfg, ckpt = load_checkpoint(checkpoint, device=device)
    tokens = np.memmap(val_tokens, dtype=np.uint32, mode="r")
    n_blocks = 1 + (len(tokens) - block_size - 1) // block_size
    n_blocks -= n_blocks % batch_size  # DataLoader(drop_last=True) in the notebook
    if max_blocks:
        n_blocks = min(n_blocks, max_blocks - max_blocks % batch_size)
    if n_blocks < 1:
        raise SystemExit(f"Blocks are scored {batch_size} at a time, so at least {batch_size} blocks of {block_size} tokens are needed.")

    total_loss, total_tokens, start = 0.0, 0, time.time()
    for b in range(0, n_blocks, batch_size):
        rows = [tokens[i * block_size : i * block_size + block_size + 1].astype(np.int64) for i in range(b, b + batch_size)]
        chunk = torch.from_numpy(np.stack(rows)).to(device)
        logits, _ = model(chunk[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size).float(), chunk[:, 1:].reshape(-1))
        total_loss += loss.item() * chunk[:, 1:].numel()
        total_tokens += chunk[:, 1:].numel()

    val_loss = total_loss / total_tokens
    return {
        "checkpoint": os.path.basename(checkpoint),
        "attention": "hybrid" if len(cfg.global_layers) < cfg.n_layer else "full",
        "blocks": n_blocks,
        "tokens_scored": total_tokens,
        "val_loss": round(val_loss, 6),
        "perplexity": round(math.exp(min(val_loss, 20)), 4),
        "stored_best_val_loss": ckpt.get("best_val_loss"),
        "seconds": round(time.time() - start, 1),
    }


def word_overlap(pred_path, gold_path):
    """Count predicted words that equal the reference word at the same position; returns (matches, reference words)."""
    with open(pred_path, "r", encoding="utf-8") as f:
        preds = json.load(f)
    with open(gold_path, "r", encoding="utf-8") as f:
        golds = json.load(f)
    correct = total = 0
    for key, gold in golds.items():
        if key not in preds:
            continue
        pred_words, gold_words = _text(preds[key]).split(), _text(gold).split()
        correct += sum(p == g for p, g in zip(pred_words, gold_words))
        total += len(gold_words)
    return correct, total


def main():
    """Score perplexity (--checkpoint with --val_tokens) or compare a prediction file with its references."""
    parser = argparse.ArgumentParser(description="Phase 01 evaluation")
    parser.add_argument("--checkpoint", type=str, default=None, help="Phase 1 checkpoint (.pt) for perplexity")
    parser.add_argument("--val_tokens", type=str, default=None, help="uint32 token file (val_tokens.bin)")
    parser.add_argument("--max_blocks", type=int, default=None, help="Score only the first N blocks (quick check)")
    parser.add_argument("--prediction_file", type=str, default=None)
    parser.add_argument("--ground_truth_file", type=str, default=None)
    parser.add_argument("--output_json", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    print("=== Phase 01: Legal Language Model Evaluation ===")
    if args.checkpoint and args.val_tokens:
        result = perplexity(_resolve(args.checkpoint), _resolve(args.val_tokens),
                            max_blocks=args.max_blocks, device=args.device)
        print(json.dumps(result, indent=2))
        if args.output_json:
            with open(args.output_json, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2)
        return

    if args.prediction_file and args.ground_truth_file:
        pred_path, gold_path = _resolve(args.prediction_file), _resolve(args.ground_truth_file)
        for p in (pred_path, gold_path):
            if not os.path.exists(p):
                sys.exit(f"[ERROR] File not found: {p}")
        correct, total = word_overlap(pred_path, gold_path)
        if total == 0:
            sys.exit("[ERROR] No shared ids between predictions and references.")
        print(f"Same-position word match: {correct / total:.4f} ({correct}/{total} reference words)")
        return

    parser.error(
        "Give --checkpoint and --val_tokens for perplexity, or --prediction_file and "
        "--ground_truth_file for word overlap. The Codabench test references are private."
    )


if __name__ == "__main__":
    main()
