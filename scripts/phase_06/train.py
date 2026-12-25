"""Phase 6: train the V2 evidence writer, the one trained part of the submitted pipeline.

The Phase 1 V2 model is frozen and gets LoRA adapters (rank 32) on all 74 linear layers,
plus trainable final norms: 4,967,424 trainable values. It learns to write a judgment's
reference summary from the packed judgment (512 tokens in, up to 300 out). V1, which
writes the final headnote, is used as trained in Phase 1 and needs no Phase 6 training.

Recipe of the submitted run: 1 epoch over the training 90%, 2 judgments per step and
8 steps per update (16 per update), AdamW (weight decay 0.01), learning rate warmed up
over 30 updates to 3e-4 then cosine down to 1e-5, gradient clipping 1.0, fp16.

  python scripts/phase_06/train.py --v2_checkpoint v2_model.pt --data_file train.json

The adapters go to checkpoints/phase_06/phase6_v2_evidence_lora.pt (about 20 MB). Before
and after training it prints the loss on held-out validation judgments.
"""

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)
from src.phase_06.data import load_records, split_train_val  # noqa: E402
from src.phase_06.lora import adapter_state_dict, add_lora_to_v2  # noqa: E402
from src.phase_06.packing import pack_lead_tail  # noqa: E402
from src.phase_06.tokenizer import load_phase1_tokenizer  # noqa: E402
from src.phase_06.v2_model import PAD_TOKEN_ID, load_v2_checkpoint  # noqa: E402


def parse_args():
    """Command-line options."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--v2_checkpoint", required=True, help="the Phase 1 V2 model, e.g. v2_model.pt")
    p.add_argument("--data_file", required=True, help="training JSON, a list of {id, document, summary}")
    p.add_argument("--tokenizer", default=None, help="BPE vocabulary (default: checkpoints/bpe_en_25k.json)")
    p.add_argument("--output_dir", default=os.path.join("checkpoints", "phase_06"))
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--micro_batch", type=int, default=2)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min_lr", type=float, default=1e-5)
    p.add_argument("--warmup_steps", type=int, default=30)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--alpha", type=float, default=64.0)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--max_steps", type=int, default=None, help="stop after this many updates (for a quick check)")
    p.add_argument("--limit", type=int, default=None, help="use only the first N training judgments")
    p.add_argument("--eval_records", type=int, default=50, help="validation judgments for the held-out loss")
    p.add_argument("--amp", choices=["fp16", "bf16", "none"], default="fp16")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def seed_everything(seed):
    """Fix every random number generator, so the data order and dropout repeat run to run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def encode_pairs(records, tokenizer, max_source=512, max_target=300):
    """Judgment -> encoder tokens; summary -> decoder input (<s> ...) and labels (... </s>), shifted by one."""
    pairs = []
    for r in records:
        packed = pack_lead_tail(r["document"], tokenizer, max_tokens=max_source, lead_ratio=0.67)
        source = tokenizer.encode(packed, add_bos=True, add_eos=False)[:max_source]
        target = tokenizer.encode(r["summary"], add_bos=True, add_eos=True)[:max_target]
        pairs.append((source, target[:-1], target[1:]))
    return pairs


def collate(batch):
    """Pad with id 0; the loss ignores label 0, so padding is not scored."""
    out = []
    for column in range(3):
        rows = [b[column] for b in batch]
        padded = torch.full((len(rows), max(len(r) for r in rows)), PAD_TOKEN_ID, dtype=torch.long)
        for i, r in enumerate(rows):
            padded[i, :len(r)] = torch.tensor(r)
        out.append(padded)
    return out


def learning_rate(step, total, args):
    """Linear warm-up to args.lr over warmup_steps updates, then a cosine curve down to args.min_lr."""
    if step < args.warmup_steps:
        return args.lr * (step + 1) / args.warmup_steps
    progress = (step - args.warmup_steps) / max(1, total - args.warmup_steps)
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def held_out_loss(model, pairs, args, dtype):
    """Average next-token loss on held-out judgments, one at a time (lower is better)."""
    model.eval()
    losses = []
    for source, dec_in, labels in pairs:
        batch = [t.to(args.device) for t in collate([(source, dec_in, labels)])]
        with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None and args.device.startswith("cuda")):
            losses.append(model(*batch)[1].item())
    model.train()
    return float(np.mean(losses)) if losses else float("nan")


def main():
    """Split the data, tokenise it, add adapters to the frozen V2 model, train, then save the adapters."""
    args = parse_args()
    seed_everything(args.seed)
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "none": None}[args.amp]
    tokenizer = load_phase1_tokenizer(args.tokenizer)
    train_records, val_records = split_train_val(load_records(args.data_file))
    train_records = train_records[:args.limit] if args.limit else train_records
    print(f"Training judgments: {len(train_records)}; validation: {len(val_records)} (held out)")
    start = time.time()
    train_pairs = encode_pairs(train_records, tokenizer)
    val_pairs = encode_pairs(val_records[:args.eval_records], tokenizer)
    print(f"Tokenised in {time.time() - start:.0f}s")

    model = load_v2_checkpoint(args.v2_checkpoint, device=args.device)
    trainable = add_lora_to_v2(model, rank=args.rank, alpha=args.alpha, dropout=args.dropout)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable values: {trainable:,} of {sum(p.numel() for p in model.parameters()):,}")
    model.train()
    print(f"Held-out loss before training: {held_out_loss(model, val_pairs, args, dtype):.4f}")

    loader = DataLoader(train_pairs, batch_size=args.micro_batch, shuffle=True, collate_fn=collate,
                        generator=torch.Generator().manual_seed(args.seed))
    total = (len(loader) // args.grad_accum) * args.epochs  # an epoch's last incomplete group makes no update
    if args.max_steps:
        total = min(total, args.max_steps)
    if total == 0:  # the adapters would be saved untrained
        raise SystemExit("Too few judgments for one update: raise --limit or lower --grad_accum.")
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    # The submitted run used fp16 without loss scaling; the scaler keeps small gradients from rounding to zero.
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16 and args.device.startswith("cuda"))
    step, window, history = 0, [], []
    optimizer.zero_grad()
    for epoch in range(args.epochs):
        for i, batch in enumerate(loader):
            source, dec_in, labels = (t.to(args.device) for t in batch)
            with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None and args.device.startswith("cuda")):
                loss = model(source, dec_in, labels)[1]
            scaler.scale(loss / args.grad_accum).backward()
            window.append(loss.item())
            if (i + 1) % args.grad_accum:  # keep adding gradients until a full update's worth
                continue
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step, total, args)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            step += 1
            if step % 20 == 0 or step == total:
                history.append({"step": step, "loss": float(np.mean(window)), "lr": optimizer.param_groups[0]["lr"]})
                print(f"update {step}/{total}: loss {history[-1]['loss']:.4f}, lr {history[-1]['lr']:.2e} "
                      f"({time.time() - start:.0f}s)", flush=True)
                window = []
            if step >= total:
                break
        if step >= total:
            break

    after = held_out_loss(model, val_pairs, args, dtype)
    print(f"Held-out loss after training: {after:.4f}")
    os.makedirs(args.output_dir, exist_ok=True)
    out = os.path.join(args.output_dir, "phase6_v2_evidence_lora.pt")
    torch.save({"adapter_state_dict": adapter_state_dict(model), "rank": args.rank, "alpha": args.alpha,
                "step": step, "held_out_loss": after, "training_config": vars(args)}, out)
    with open(os.path.join(args.output_dir, "phase6_v2_evidence_lora_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"Saved {out} ({os.path.getsize(out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
