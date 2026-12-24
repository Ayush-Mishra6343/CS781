"""Phase 4: train the submitted judgment-prediction model (HLG SwiGLU-LoRMA).

What it does:
  1. Reads train/dev/test cases and cuts each judgment into up to 8 windows of
     512 tokens (cached to --windows_cache, since tokenizing takes a while).
  2. Builds the model on the frozen Phase 1 full-attention language model
     (src/phase_04/hlg_model.py).
  3. Trains with AdamW, 10% warmup then cosine decay, label-smoothed cross
     entropy, gradient accumulation and bf16/fp16 mixed precision.
  4. After each epoch, scores dev and keeps the epoch with the best macro-F1
     (each epoch's threshold is tuned on dev).
  5. Reloads the best epoch and writes test probabilities and predictions.

Outputs in --output_dir:
  hlg_swiglu_lorma_best.pt     trained weights only (adapters, pooler, global Transformer)
  training_history.json        loss, dev macro-F1 and threshold for each epoch
  dev_probabilities.npy        best epoch, dev order    } inputs for the rank blend
  test_probabilities.npy       best epoch, test order   } in scripts/phase_04/infer.py
  test_probabilities.csv       id, prob_class_1, predicted_label
  prediction_standalone.json   this model alone, at its dev-tuned threshold

The full recipe (6 epochs on about 32,000 cases) took about 1.7 hours per epoch
on an RTX 4060 laptop GPU. For a quick check of the whole pipeline:
  python scripts/phase_04/train.py --base_checkpoint v1_model.pt \
      --limit_train 16 --limit_dev 16 --limit_test 8 --epochs 1 --max_steps 2
"""

import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)
from src.common.bpe_tokenizer import load_tokenizer  # noqa: E402
from src.phase_01.model import load_checkpoint  # noqa: E402
from src.phase_04.data import load_split  # noqa: E402
from src.phase_04.ensemble import best_threshold, to_prediction_list  # noqa: E402
from src.phase_04.hlg_model import HierarchicalLocalGlobalModel, trainable_state_dict, load_trainable_state  # noqa: E402

CHECKPOINT_NAME = "hlg_swiglu_lorma_best.pt"


class CaseDataset(Dataset):
    """One item per case: its (k, 512) windows, the padding mask, and the label (-1 if unknown)."""

    def __init__(self, windows, labels=None):
        self.windows = windows
        self.labels = labels

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, i):
        w = torch.as_tensor(self.windows[i], dtype=torch.long)
        return w, w.ne(0), (int(self.labels[i]) if self.labels is not None else -1)


def collate_cases(batch):
    """Cases have different numbers of windows, so keep them as lists."""
    return [b[0] for b in batch], [b[1] for b in batch], torch.tensor([b[2] for b in batch])


def build_model(base_checkpoint, device, log=print):
    """Load the frozen Phase 1 model and wrap it with adapters, pooler and global Transformer."""
    backbone, cfg, _ = load_checkpoint(base_checkpoint, device="cpu")
    if len(backbone.global_layers) != len(backbone.blocks):
        log(f"[note] {base_checkpoint} uses local attention in some layers; the submitted model "
            "was trained on the full-attention V1 checkpoint.")
    model = HierarchicalLocalGlobalModel(backbone, rank=16, alpha=32.0).to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    log(f"Model: {n_all:,} parameters, {n_train:,} trainable ({100 * n_train / n_all:.1f}%)")
    return model


@torch.no_grad()
def predict_probabilities(model, loader, device, amp_dtype):
    """P(appeal allowed) for every case in the loader, in order."""
    model.eval()
    out = []
    for windows, masks, _ in loader:
        windows = [w.to(device, non_blocking=True) for w in windows]
        masks = [m.to(device, non_blocking=True) for m in masks]
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(windows, masks)
        out.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def main():
    """Build token windows, train the adapters, pooler and global Transformer, keep the best dev epoch, then predict the test cases."""
    p = argparse.ArgumentParser(description="Phase 4: train the HLG SwiGLU-LoRMA judgment-prediction model")
    p.add_argument("--train_file", default=os.path.join("data", "phase_04", "train.json"))
    p.add_argument("--dev_file", default=os.path.join("data", "phase_04", "dev.json"))
    p.add_argument("--test_file", default=os.path.join("data", "phase_04", "test.json"))
    p.add_argument("--base_checkpoint", required=True, help="Phase 1 full-attention (V1) model, e.g. v1_model.pt")
    p.add_argument("--tokenizer", default=None, help="BPE vocabulary (default: checkpoints/bpe_en_25k.json)")
    p.add_argument("--windows_cache", default=None, help="Folder to read/write <split>_windows.npz")
    p.add_argument("--output_dir", default=os.path.join("checkpoints", "phase_04"))
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch_size", type=int, default=4, help="cases per step (each has up to 8 windows)")
    p.add_argument("--grad_accum", type=int, default=4, help="steps per optimizer update (effective batch 16)")
    # The original script set 1.5e-4 for the adapters and 2.5e-4 for everything else,
    # but its name filter ("adapters" in the parameter name) matched nothing, so every
    # trainable weight actually trained at 2.5e-4. The default reproduces what ran.
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup", type=float, default=0.10, help="fraction of updates spent warming up")
    p.add_argument("--label_smoothing", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=781)
    p.add_argument("--limit_train", type=int, default=None, help="use only the first N cases (quick runs)")
    p.add_argument("--limit_dev", type=int, default=None)
    p.add_argument("--limit_test", type=int, default=None)
    p.add_argument("--max_steps", type=int, default=None, help="stop each epoch after N optimizer updates")
    p.add_argument("--log_every", type=int, default=500, help="print the running loss every N batches")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    amp_dtype = None
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    os.makedirs(args.output_dir, exist_ok=True)
    log = lambda msg: print(msg, flush=True)  # noqa: E731
    log(f"Device: {device} | mixed precision: {amp_dtype}")

    # 1. Data: ids, labels and token windows for each split.
    tokenizer = load_tokenizer(args.tokenizer)
    splits = {}
    for split, path, labelled, limit in (("train", args.train_file, True, args.limit_train),
                                         ("dev", args.dev_file, True, args.limit_dev),
                                         ("test", args.test_file, False, args.limit_test)):
        cases, windows = load_split(split, path, labelled, tokenizer, args.windows_cache, limit, log)
        splits[split] = (cases, windows)
        summary = f"{split}: {len(cases):,} cases, {sum(len(w) for w in windows):,} windows"
        if labelled:
            summary += f", {np.mean([c['label'] for c in cases]):.1%} allowed"
        log(summary)

    train_cases, train_windows = splits["train"]
    dev_cases, dev_windows = splits["dev"]
    test_cases, test_windows = splits["test"]
    dev_y = np.array([c["label"] for c in dev_cases])

    train_loader = DataLoader(CaseDataset(train_windows, [c["label"] for c in train_cases]),
                              batch_size=args.batch_size, shuffle=True, collate_fn=collate_cases)
    dev_loader = DataLoader(CaseDataset(dev_windows), batch_size=args.batch_size * 2, collate_fn=collate_cases)
    test_loader = DataLoader(CaseDataset(test_windows), batch_size=args.batch_size * 2, collate_fn=collate_cases)

    # 2. Model and optimizer.
    model = build_model(args.base_checkpoint, device, log)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    total_updates = max(1, (len(train_loader) // args.grad_accum) * args.epochs)
    warmup_updates = int(args.warmup * total_updates)

    def lr_multiplier(update):
        """Learning-rate factor: linear warm-up, then a cosine down to zero."""
        if update < warmup_updates:
            return update / max(1, warmup_updates)
        progress = (update - warmup_updates) / max(1, total_updates - warmup_updates)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_multiplier)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype is not None)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    # 3. Train, scoring dev after each epoch.
    history, best = [], {"macro_f1": -1.0}
    ckpt_path = os.path.join(args.output_dir, CHECKPOINT_NAME)
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, loss_sum, seen, updates = time.time(), 0.0, 0, 0
        optimizer.zero_grad(set_to_none=True)
        for batch_idx, (windows, masks, labels) in enumerate(train_loader, 1):
            windows = [w.to(device, non_blocking=True) for w in windows]
            masks = [m.to(device, non_blocking=True) for m in masks]
            labels = labels.to(device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                loss = criterion(model(windows, masks), labels)
            scaler.scale(loss / args.grad_accum).backward()
            loss_sum += float(loss.detach()) * len(labels)
            seen += len(labels)
            if batch_idx % args.grad_accum == 0 or batch_idx == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                updates += 1
            if batch_idx % args.log_every == 0:
                log(f"epoch {epoch} batch {batch_idx}/{len(train_loader)} loss {loss_sum / seen:.4f} "
                    f"({(time.time() - start) / 60:.1f} min)")
            if args.max_steps is not None and updates >= args.max_steps:
                break

        dev_probs = predict_probabilities(model, dev_loader, device, amp_dtype)
        f1, threshold, accuracy = best_threshold(dev_y, dev_probs)
        record = {"epoch": epoch, "train_loss": loss_sum / max(1, seen), "dev_macro_f1": f1,
                  "dev_accuracy": accuracy, "calibrated_threshold": threshold,
                  "epoch_time_seconds": time.time() - start}
        history.append(record)
        log(f"epoch {epoch}: train loss {record['train_loss']:.4f} | dev macro-F1 {f1:.4f} "
            f"(accuracy {accuracy:.4f} at threshold {threshold:.3f}) | {record['epoch_time_seconds'] / 60:.1f} min")
        if device.type == "cuda":
            log(f"  peak GPU memory so far: {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
        if f1 > best["macro_f1"]:
            best = {"macro_f1": f1, "epoch": epoch, "threshold": threshold, "accuracy": accuracy}
            torch.save({"model_state": trainable_state_dict(model), "epoch": epoch, "dev_macro_f1": f1,
                        "dev_accuracy": accuracy, "threshold": threshold}, ckpt_path)
            np.save(os.path.join(args.output_dir, "dev_probabilities.npy"), dev_probs)
            log(f"  new best, saved {ckpt_path}")
        with open(os.path.join(args.output_dir, "training_history.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    # 4. Test predictions from the best epoch. (The original script reused the
    # last epoch's adapters here, because its checkpoint had none; this reloads all of them.)
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    missing = load_trainable_state(model, saved["model_state"])
    assert not missing, f"checkpoint is missing {missing[:3]}"
    test_probs = predict_probabilities(model, test_loader, device, amp_dtype)
    test_ids = [c["id"] for c in test_cases]
    test_pred = (test_probs >= best["threshold"]).astype(int)
    np.save(os.path.join(args.output_dir, "test_probabilities.npy"), test_probs)
    with open(os.path.join(args.output_dir, "test_probabilities.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "prob_class_1", "predicted_label"])
        writer.writerows([i, f"{pr:.6f}", int(y)] for i, pr, y in zip(test_ids, test_probs, test_pred))
    with open(os.path.join(args.output_dir, "prediction_standalone.json"), "w", encoding="utf-8") as f:
        json.dump(to_prediction_list(test_ids, test_pred), f, indent=2)
    log(f"Best epoch {best['epoch']}: dev macro-F1 {best['macro_f1']:.4f} at threshold {best['threshold']:.3f}. "
        f"Wrote {len(test_ids):,} test predictions to {args.output_dir}")


if __name__ == "__main__":
    main()
