r"""Phase 2: train the legal named-entity tagger (the submitted method).

Task: mark every legal entity in a court judgment with its exact character
span and one of 12 labels (appellant, respondent, both sides' counsel, judge,
witness, authority, court, statute, precedent, date, case number). Score:
strict macro-F1, where a span counts only if start, end and label all match.

Method, ported from the notebook that made the submission
(notebooks/phase_02_legal_ner/historical_experiments/
Legal_NER_Phase2_CharacterBoundary_6Epoch_Calibrated_FIXED.ipynb; the same
code is experiment EXP-1D in 00_BEST_OFFICIAL_IMPLEMENTATION.ipynb):
  1. Start from the Phase 1 V1 language model (the course allows no other
     pretrained model) and add a small per-character tagging head
     (src/phase_02/boundary_model.py). Tagging characters instead of tokens
     keeps entity edges exact even when they fall inside a token.
  2. Fine-tune all of it for 6 epochs on 63 of the 70 labelled documents;
     the other 7 are held out for validation (src/phase_02/data.py).
  3. Keep the epoch with the best validation strict macro-F1.
  4. Choose one score bias per label on the validation documents
     (src/phase_02/decoding.py), then tag the test documents.

Settings, as in the notebook: windows of 1,024 tokens overlapping by 512;
batch 4; AdamW, learning rate 1e-5 for the language model and 3e-4 for the
head, weight decay 0.01; 5% warm-up, then cosine decay to 10%; gradients
clipped at 1.0; class-weighted focal loss (gamma 1.5); full precision.
--amp switches to bfloat16 for speed, which changes the numbers slightly.

Outputs, in --output_dir:
  char_boundary_best.pt    weights, character vocabulary, label biases and
                           settings (about 440 MB)
  training_history.json    loss and validation scores per epoch
  validation_scores.json   validation scores before and after calibration
  prediction.json          test predictions, if fold3-text.json was found

Quick check (a few documents and steps):
  python scripts/phase_02/train.py --data_dir data/phase_02 --base_checkpoint v1_model.pt \
      --limit_train_docs 4 --limit_val_docs 2 --limit_test_docs 2 --max_steps 5 --epochs 1
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict
from functools import partial

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from src.common.bpe_tokenizer import load_tokenizer  # noqa: E402
from src.phase_02.boundary_model import (  # noqa: E402
    HEAD_SETTINGS, MODEL_INPUTS, CharacterBoundaryNER, WeightedFocalLoss, autocast_context,
    build_backbone, tag_class_weights,
)
from src.phase_02.data import (  # noqa: E402
    LABELS, check_spans, find_data_files, load_training_documents, read_labels, read_texts,
    split_documents, write_predictions,
)
from src.phase_02.decoding import calibrate_biases, decode_documents, document_scores  # noqa: E402
from src.phase_02.metrics import format_scores, strict_span_scores  # noqa: E402
from src.phase_02.windows import (  # noqa: E402
    WINDOW_OVERLAP, WINDOW_TOKENS, OffsetTokenizer, bio_tags, build_char_vocab, build_windows,
    collate_windows,
)

CHECKPOINT_NAME = "char_boundary_best.pt"


def parse_args():
    p = argparse.ArgumentParser(description="Phase 2: train the character-level legal NER tagger")
    p.add_argument("--data_dir", default="data/phase_02",
                   help="folder holding fold1/fold2 text+gold, labels.txt and (optionally) fold3-text.json")
    p.add_argument("--base_checkpoint", required=True, help="Phase 1 full-attention (V1) model, e.g. v1_model.pt")
    p.add_argument("--tokenizer", default=None, help="BPE vocabulary (default: checkpoints/bpe_en_25k.json)")
    p.add_argument("--output_dir", default="checkpoints/phase_02")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--backbone_lr", type=float, default=1e-5)
    p.add_argument("--head_lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--focal_gamma", type=float, default=1.5)
    p.add_argument("--window_tokens", type=int, default=WINDOW_TOKENS)
    p.add_argument("--window_overlap", type=int, default=WINDOW_OVERLAP)
    p.add_argument("--validation_fraction", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--freeze_backbone", action="store_true", help="train only the head (faster, weaker)")
    p.add_argument("--amp", action="store_true", help="bfloat16 mixed precision (the notebook used full precision)")
    p.add_argument("--limit_train_docs", type=int, default=None, help="for quick checks")
    p.add_argument("--limit_val_docs", type=int, default=None, help="for quick checks")
    p.add_argument("--limit_test_docs", type=int, default=None, help="for quick checks")
    p.add_argument("--max_steps", type=int, default=None, help="stop after this many updates (quick checks)")
    p.add_argument("--skip_test", action="store_true", help="don't tag fold3-text.json")
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def set_seed(seed: int) -> None:
    """Fix every random number generator, so a run repeats."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def warmup_cosine(total_steps: int):
    """Learning-rate multiplier: linear warm-up over 5% of the steps (at least
    0.1), then cosine decay from 1.0 to 0.1. Same formula as the notebook."""
    warmup = max(1, int(0.05 * total_steps))

    def multiplier(step: int) -> float:
        """Learning-rate factor: linear warm-up (never below 0.10), then a cosine from 1.0 down to 0.10."""
        if step < warmup:
            return max(0.10, (step + 1) / warmup)
        progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * progress))
    return multiplier


def save_checkpoint(path, model, cfg, char_to_id, tags, args, epoch, val_f1, biases=None):
    """Everything infer.py needs: weights, the backbone's shape, the character
    vocabulary, the tag list, the window settings and the label biases."""
    torch.save({
        "architecture": "V1CharacterBoundaryNERModel",
        "model_state_dict": model.state_dict(),
        "backbone_config": asdict(cfg),
        "head_config": dict(HEAD_SETTINGS),
        "char_to_id": char_to_id,
        "labels": list(LABELS),
        "bio_labels": list(tags),
        "window_tokens": args.window_tokens,
        "window_overlap": args.window_overlap,
        "epoch": epoch,
        "val_strict_macro_f1": float(val_f1),
        "biases": biases,
        "settings": {k: v for k, v in vars(args).items() if isinstance(v, (str, int, float, bool, type(None)))},
    }, path)


def main():
    """Train the character-level tagger, keep the epoch with the best validation strict macro-F1, calibrate per-label offsets on validation, then tag the test documents."""
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)
    amp_dtype = torch.bfloat16 if args.amp else None
    if args.amp and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise SystemExit("--amp needs a GPU with bfloat16 support")
    os.makedirs(args.output_dir, exist_ok=True)

    # ---- data ------------------------------------------------------------
    files = find_data_files(args.data_dir)
    needed = ["fold1-text.json", "fold1-gold.json", "fold2-text.json", "fold2-gold.json"]
    missing = [name for name in needed if name not in files]
    if missing:
        raise SystemExit(f"Missing {missing} under {args.data_dir}. Download Phase_2_LNER from the "
                         "Hugging Face dataset Exploration-Lab/CS-781-Capstone (see data/README.md).")
    if "labels.txt" in files:
        read_labels(files["labels.txt"])  # checks it names the expected 12 labels
    texts, gold = load_training_documents([files["fold1-text.json"], files["fold2-text.json"]],
                                          [files["fold1-gold.json"], files["fold2-gold.json"]])
    train_ids, val_ids = split_documents(list(texts), args.seed, args.validation_fraction)
    train_ids, val_ids = train_ids[:args.limit_train_docs], val_ids[:args.limit_val_docs]
    print(f"Documents: {len(texts)} labelled -> {len(train_ids)} train, {len(val_ids)} validation", flush=True)

    tokenizer = load_tokenizer(args.tokenizer)
    offsets = OffsetTokenizer(tokenizer)
    char_to_id = build_char_vocab(texts[d] for d in train_ids)  # training text only
    tags = bio_tags(LABELS)
    tag_to_id = {tag: i for i, tag in enumerate(tags)}
    started = time.time()
    make = partial(build_windows, texts=texts, gold=gold, offset_tokenizer=offsets, char_to_id=char_to_id,
                   tag_to_id=tag_to_id, window_tokens=args.window_tokens, overlap=args.window_overlap)
    train_windows, val_windows = make(train_ids), make(val_ids)
    print(f"Windows: {len(train_windows)} train, {len(val_windows)} validation "
          f"({time.time() - started:.1f}s); {len(char_to_id) + 2} character ids", flush=True)

    # ---- model, loss, optimiser -------------------------------------------
    backbone, cfg = build_backbone(checkpoint=args.base_checkpoint)
    model = CharacterBoundaryNER(backbone, len(char_to_id) + 2, len(tags),
                                 freeze_backbone=args.freeze_backbone).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {sum(p.numel() for p in model.parameters()):,} parameters, {trainable:,} trainable", flush=True)

    class_weights, tag_counts = tag_class_weights(train_windows, len(tags))
    print(f"Characters with a target: {int(tag_counts.sum()):,}; O share {tag_counts[0] / tag_counts.sum():.2%}")
    unseen = [tag for tag, count in zip(tags, tag_counts.tolist()) if count == 0]
    if unseen:
        print(f"Warning: no training character is tagged {unseen}. The class weighting then gives these tags "
              "huge weights and the model may learn to predict nothing. (All 25 tags occur in the real data.)")
    criterion = WeightedFocalLoss(class_weights.to(device), gamma=args.focal_gamma).to(device)
    groups = [{"params": model.char_head.parameters(), "lr": args.head_lr, "weight_decay": args.weight_decay}]
    if not args.freeze_backbone:
        groups.insert(0, {"params": model.backbone.parameters(), "lr": args.backbone_lr,
                          "weight_decay": args.weight_decay})
    optimizer = torch.optim.AdamW(groups)
    pad_id = tokenizer.pad_token_id
    loader = DataLoader(train_windows, batch_size=args.batch_size, shuffle=True,
                        collate_fn=partial(collate_windows, pad_token_id=pad_id))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_cosine(max(1, len(loader) * args.epochs)))

    # ---- training ---------------------------------------------------------
    checkpoint_path = os.path.join(args.output_dir, CHECKPOINT_NAME)
    val_gold = {d: gold[d] for d in val_ids}
    val_lengths = {d: len(texts[d]) for d in val_ids}
    history, best_f1, best_epoch, step = [], -1.0, 0, 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, args.epochs + 1):
        model.train()
        started, loss_sum, batches = time.time(), 0.0, 0
        for batch in loader:
            inputs = {name: batch[name].to(device, non_blocking=True) for name in MODEL_INPUTS}
            targets = batch["char_labels"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, amp_dtype):
                logits = model(**inputs)
            loss = criterion(logits.float(), targets)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Loss became {loss.item()} at epoch {epoch}, step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            loss_sum, batches, step = loss_sum + float(loss), batches + 1, step + 1
            if step % args.log_every == 0:
                print(f"  step {step}: loss {loss_sum / batches:.4f}", flush=True)
            if args.max_steps and step >= args.max_steps:
                break

        val_scores_by_doc, val_loss = document_scores(model, val_windows, val_lengths, device, args.batch_size,
                                                      pad_id, len(tags), criterion, amp_dtype)
        scores = strict_span_scores(val_gold, decode_documents(val_scores_by_doc, tags), LABELS, val_ids)
        row = {"epoch": epoch, "steps": step, "train_loss": loss_sum / max(batches, 1), "val_loss": val_loss,
               "strict_macro_f1": scores["strict_macro_f1"], "macro_precision": scores["strict_macro_precision"],
               "macro_recall": scores["strict_macro_recall"], "seconds": round(time.time() - started, 1),
               "backbone_lr": optimizer.param_groups[0]["lr"], "head_lr": optimizer.param_groups[-1]["lr"]}
        if device.type == "cuda":
            row["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated(device) / 1e9, 2)
        history.append(row)
        print(f"Epoch {epoch}/{args.epochs}: train loss {row['train_loss']:.4f} | val loss {val_loss:.4f} | "
              f"val strict macro-F1 {row['strict_macro_f1']:.4f} (P {row['macro_precision']:.4f}, "
              f"R {row['macro_recall']:.4f}) | {row['seconds']}s", flush=True)
        if scores["strict_macro_f1"] > best_f1:
            best_f1, best_epoch = scores["strict_macro_f1"], epoch
            save_checkpoint(checkpoint_path, model, cfg, char_to_id, tags, args, epoch, best_f1)
            print(f"  saved the best model so far to {checkpoint_path}", flush=True)
        if args.max_steps and step >= args.max_steps:
            break
    with open(os.path.join(args.output_dir, "training_history.json"), "w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)

    # ---- calibrate on validation with the best epoch's weights -------------
    del optimizer, scheduler
    if best_epoch != history[-1]["epoch"]:
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
        model.load_state_dict(saved["model_state_dict"])
        del saved
    print(f"Best epoch {best_epoch}: validation strict macro-F1 {best_f1:.4f}. Calibrating label biases:")
    val_scores_by_doc, _ = document_scores(model, val_windows, val_lengths, device, args.batch_size, pad_id,
                                           len(tags), amp_dtype=amp_dtype)
    biases, raw, calibrated = calibrate_biases(val_scores_by_doc, val_gold, tags)
    print(f"Validation strict macro-F1: {raw['strict_macro_f1']:.4f} raw -> "
          f"{calibrated['strict_macro_f1']:.4f} calibrated (chosen on these same documents, so optimistic)")
    print(format_scores(calibrated))
    save_checkpoint(checkpoint_path, model, cfg, char_to_id, tags, args, best_epoch, best_f1, biases)
    with open(os.path.join(args.output_dir, "validation_scores.json"), "w", encoding="utf-8") as handle:
        json.dump({"best_epoch": best_epoch, "validation_documents": val_ids, "biases": biases,
                   "raw": raw, "calibrated": calibrated}, handle, indent=2)

    # ---- tag the test documents --------------------------------------------
    if args.skip_test or "fold3-text.json" not in files:
        print("No test file tagged (fold3-text.json not found or --skip_test).")
        return
    test_texts = read_texts(files["fold3-text.json"])
    test_ids = list(test_texts)[:args.limit_test_docs]
    test_texts = {d: test_texts[d] for d in test_ids}
    test_windows = build_windows(test_ids, test_texts, None, offsets, char_to_id, tag_to_id,
                                 args.window_tokens, args.window_overlap)
    test_scores, _ = document_scores(model, test_windows, {d: len(t) for d, t in test_texts.items()}, device,
                                     args.batch_size, pad_id, len(tags), amp_dtype=amp_dtype)
    predictions = decode_documents(test_scores, tags, biases)
    check_spans(test_texts, predictions, what="predictions")
    prediction_path = os.path.join(args.output_dir, "prediction.json")
    write_predictions(predictions, prediction_path)
    print(f"Wrote {sum(map(len, predictions.values())):,} spans for {len(predictions)} test documents "
          f"to {prediction_path}")


if __name__ == "__main__":
    main()
