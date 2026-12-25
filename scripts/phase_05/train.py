"""Phase 5: train the statute-identification model (V1 HLG-SwiGLU-LoRMA).

Task: given a judgment (names masked), list which of 100 statutes it applies.
This is multi-label: a case can have several statutes.

What it does:
  1. Tokenizes each case into up to 4 windows of 512 tokens (cached to
     --cache_dir, since the 42,750 training cases take a few minutes).
  2. Builds the model (src/phase_05/models.py): the frozen Phase 1
     full-attention model with SwiGLU-LoRMA adapters on its query and value
     projections, a pooler per window, a 2-layer Transformer across the
     windows, and one learned query per statute that reads the windows.
  3. Trains with AdamW, cosine decay, binary cross-entropy per statute, fp16
     mixed precision and gradient accumulation.
  4. After each epoch, scores dev and picks the single probability threshold
     (0.05 to 0.90) with the best macro-F1. Keeps the best epoch.
  5. Reloads the best epoch and writes test probabilities and predictions.

The settings are those of the original training run, which reached dev
macro-F1 0.2212 after 4 epochs (about 1 hour per epoch on an RTX 4060 laptop
GPU, 5.1 GB peak GPU memory). That run's weights were not kept.

Outputs in --output_dir:
  hlg_lsi_best.pt           trained weights only (adapters, pooler, Transformer, head)
  training_history.json     loss, dev macro-F1, micro-F1 and threshold per epoch
  dev_probabilities.npy     best epoch, [dev cases, 100]
  test_probabilities.npy    best epoch, [test cases, 100]
  prediction.json           [{"id": ..., "pred": [statute ids]}], the Codabench format

Quick check of the whole pipeline (about a minute):
  python scripts/phase_05/train.py --base_checkpoint v1_model.pt \
      --limit_train 64 --limit_dev 16 --limit_test 8 --epochs 1
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)
from src.common.bpe_tokenizer import load_tokenizer  # noqa: E402
from src.common.trainable_state import load_trainable_state, trainable_state_dict  # noqa: E402
from src.phase_01.model import ModelConfig  # noqa: E402
from src.phase_05.evaluate import find_best_global_threshold, format_predictions  # noqa: E402
from src.phase_05.models import HLGSwiGLULoRMALSI, V1LegalLM  # noqa: E402
from src.phase_05.utils import set_seed  # noqa: E402
from src.phase_05.windows import MAX_WINDOWS, NUM_LABELS, load_split, masks_from_lengths  # noqa: E402

CHECKPOINT_NAME = "hlg_lsi_best.pt"


def build_model(base_checkpoint, device, log=print):
    """Load the frozen Phase 1 V1 model and add the Phase 5 adapters, pooler, Transformer and head."""
    ckpt = torch.load(base_checkpoint, map_location="cpu", weights_only=True, mmap=True)
    cfg = ModelConfig.from_dict(ckpt["config"])  # reads the notebooks' key names and those of scripts/phase_01/train.py
    if len(cfg.global_layers) < cfg.n_layer:  # its weights would load below, but run with the wrong attention
        raise SystemExit("Phase 5 needs a full-attention (V1) checkpoint; this one has hybrid attention.")
    backbone = V1LegalLM(vocab_size=cfg.vocab_size, n_embd=cfg.n_embd, n_layer=cfg.n_layer, n_head=cfg.n_head,
                         n_kv_head=cfg.n_kv_head, max_seq_len=cfg.max_seq_len, ffn_multiplier=cfg.ffn_multiplier,
                         dropout=cfg.dropout)
    backbone.load_state_dict(ckpt["model_state_dict"], strict=True)  # fails loudly on the wrong checkpoint
    del ckpt
    model = HLGSwiGLULoRMALSI(backbone=backbone, num_labels=NUM_LABELS, hidden_dim=cfg.n_embd, lorma_rank=16,
                              lorma_alpha=32.0, lorma_dropout=0.05, max_windows=MAX_WINDOWS,
                              use_label_queries=True).to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    log(f"Model: {n_all:,} parameters, {n_train:,} trainable ({100 * n_train / n_all:.1f}%)")
    return model


def make_loader(data, batch_size, shuffle=False):
    """Batches of (tokens, lengths[, targets]) straight from the compact arrays."""
    tensors = [torch.from_numpy(data["tokens"]), torch.from_numpy(data["lengths"])]
    if data.get("targets") is not None:
        tensors.append(torch.from_numpy(data["targets"]))
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle,
                      pin_memory=torch.cuda.is_available())


def to_device(tokens, lengths, device):
    """int32 tokens and int16 lengths -> the model's three inputs, built on the device."""
    lengths = lengths.to(device, non_blocking=True).long()
    token_mask, window_mask = masks_from_lengths(lengths)
    return tokens.to(device, non_blocking=True).long(), token_mask, window_mask


@torch.no_grad()
def predict_probabilities(model, loader, device, use_amp):
    """Probability of each statute, [cases, 100], in loader order."""
    model.eval()
    out = []
    for batch in loader:
        inputs = to_device(batch[0], batch[1], device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(*inputs)
        out.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, NUM_LABELS), np.float32)


def main():
    """Train the adapters, pooler, cross-window Transformer and statute head, keep the best dev epoch with its threshold, then predict the test cases."""
    p = argparse.ArgumentParser(description="Phase 5: train the V1 HLG-SwiGLU-LoRMA statute-identification model")
    p.add_argument("--train_file", default=os.path.join("data", "phase_05", "train.json"))
    p.add_argument("--dev_file", default=os.path.join("data", "phase_05", "dev.json"))
    p.add_argument("--test_file", default=os.path.join("data", "phase_05", "test.json"))
    p.add_argument("--base_checkpoint", required=True, help="Phase 1 full-attention (V1) model, e.g. v1_model.pt")
    p.add_argument("--tokenizer", default=None, help="BPE vocabulary (default: checkpoints/bpe_en_25k.json)")
    p.add_argument("--cache_dir", default=None, help="folder to read/write <split>_windows.npz")
    p.add_argument("--output_dir", default=os.path.join("checkpoints", "phase_05"))
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=8, help="cases per step (4 windows each)")
    p.add_argument("--grad_accum", type=int, default=4, help="steps per optimizer update (effective batch 32)")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit_train", type=int, default=None, help="use only the first N cases (quick runs)")
    p.add_argument("--limit_dev", type=int, default=None)
    p.add_argument("--limit_test", type=int, default=None)
    p.add_argument("--max_steps", type=int, default=None, help="end each epoch after N optimizer updates")
    p.add_argument("--log_every", type=int, default=500, help="print the running loss every N batches")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    use_amp = device.type == "cuda"
    os.makedirs(args.output_dir, exist_ok=True)
    log = lambda msg: print(msg, flush=True)  # noqa: E731
    log(f"Device: {device} | fp16 mixed precision: {use_amp}")

    # 1. Data.
    tokenizer = load_tokenizer(args.tokenizer)
    train = load_split("train", args.train_file, tokenizer, True, args.cache_dir, args.limit_train, log)
    dev = load_split("dev", args.dev_file, tokenizer, True, args.cache_dir, args.limit_dev, log)
    test = load_split("test", args.test_file, tokenizer, False, args.cache_dir, args.limit_test, log)
    for name, d in (("train", train), ("dev", dev), ("test", test)):
        extra = f", {d['targets'].sum(1).mean():.2f} statutes per case" if d["targets"] is not None else ""
        log(f"{name}: {len(d['ids']):,} cases, {(d['lengths'] > 0).sum(1).mean():.2f} windows per case{extra}")
    train_loader = make_loader(train, args.batch_size, shuffle=True)
    dev_loader = make_loader(dev, 16)
    test_loader = make_loader(test, 16)

    # 2. Model and optimizer. Only the adapters, pooler, Transformer and head train.
    model = build_model(args.base_checkpoint, device, log)
    trainable = [q for q in model.parameters() if q.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    total_updates = max(1, (len(train_loader) // args.grad_accum) * args.epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_updates, eta_min=1e-5)
    criterion = nn.BCEWithLogitsLoss()  # one yes/no decision per statute
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # 3. Train, scoring dev after each epoch.
    history, best = [], {"macro_f1": -1.0}
    ckpt_path = os.path.join(args.output_dir, CHECKPOINT_NAME)
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, loss_sum, batches, updates = time.time(), 0.0, 0, 0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        optimizer.zero_grad(set_to_none=True)
        for tokens, lengths, targets in train_loader:
            batches += 1
            inputs = to_device(tokens, lengths, device)
            targets = targets.to(device, non_blocking=True).float()
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = criterion(model(*inputs), targets)
            scaler.scale(loss / args.grad_accum).backward()
            loss_sum += float(loss.detach())
            if batches % args.grad_accum == 0 or batches == len(train_loader):
                scaler.unscale_(optimizer)  # so clipping sees the true gradient size
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                updates += 1
            if batches % args.log_every == 0:
                log(f"epoch {epoch} batch {batches}/{len(train_loader)} loss {loss_sum / batches:.4f} "
                    f"({(time.time() - start) / 60:.1f} min)")
            if args.max_steps is not None and updates >= args.max_steps:
                break

        dev_probs = predict_probabilities(model, dev_loader, device, use_amp)
        threshold, macro_f1, metrics = find_best_global_threshold(dev["targets"], dev_probs)
        threshold = float(threshold)  # a numpy number; plain floats keep the checkpoint loadable with weights_only
        record = {"epoch": epoch, "train_loss": loss_sum / max(1, batches), "dev_macro_f1": macro_f1,
                  "dev_micro_f1": metrics["micro_f1"], "dev_subset_accuracy": metrics["subset_accuracy"],
                  "threshold": threshold, "epoch_time_seconds": time.time() - start}
        if device.type == "cuda":
            record["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 2**30
        history.append(record)
        log(f"epoch {epoch}: train loss {record['train_loss']:.4f} | dev macro-F1 {macro_f1:.4f}, "
            f"micro-F1 {metrics['micro_f1']:.4f} at threshold {threshold:.2f} | "
            f"{record['epoch_time_seconds'] / 60:.1f} min"
            + (f" | peak GPU {record['peak_gpu_gb']:.1f} GB" if "peak_gpu_gb" in record else ""))
        if macro_f1 > best["macro_f1"]:
            best = {"macro_f1": macro_f1, "epoch": epoch, "threshold": threshold}
            torch.save({"model_state": trainable_state_dict(model), "epoch": epoch, "dev_macro_f1": macro_f1,
                        "threshold": threshold}, ckpt_path)
            np.save(os.path.join(args.output_dir, "dev_probabilities.npy"), dev_probs)
            log(f"  new best, saved {ckpt_path}")
        with open(os.path.join(args.output_dir, "training_history.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    # 4. Test predictions from the best epoch, at its dev threshold.
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    missing = load_trainable_state(model, saved["model_state"])
    assert not missing, f"checkpoint is missing {missing[:3]}"
    test_probs = predict_probabilities(model, test_loader, device, use_amp)
    np.save(os.path.join(args.output_dir, "test_probabilities.npy"), test_probs)
    predictions = format_predictions(test["ids"], test_probs, thresholds=best["threshold"])
    with open(os.path.join(args.output_dir, "prediction.json"), "w", encoding="utf-8") as f:
        json.dump(predictions, f)
    log(f"Best epoch {best['epoch']}: dev macro-F1 {best['macro_f1']:.4f} at threshold {best['threshold']:.2f}. "
        f"Wrote {len(predictions):,} test predictions to {args.output_dir}")


if __name__ == "__main__":
    main()
