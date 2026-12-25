"""Phase 4 predictions: run the trained model, or blend several models' probabilities.

Two modes:

  model   Score cases with a checkpoint from scripts/phase_04/train.py.
          python scripts/phase_04/infer.py model --checkpoint checkpoints/phase_04/hlg_swiglu_lorma_best.pt \
              --base_checkpoint v1_model.pt --cases data/phase_04/test.json --output_csv test_probabilities.csv

  blend   Rank-average several models' probabilities (the submitted predictions).
          python scripts/phase_04/infer.py blend --cases data/phase_04/test.json \
              --member hlg=test_probabilities.npy v2_improved=test_probabilities_model_v2_improved.csv \
                       v1_adapter=test_probabilities_model_v1_adapter.csv v4_lora=test_probabilities_model_v4_lora.csv \
              --output_file prediction.json --output_zip submission.zip
          The default weights and threshold are the submitted ones (see src/phase_04/ensemble.py).
          Add --dev_cases dev.json --dev_member name=path ... to score the same blend on dev.
"""

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.common.bpe_tokenizer import load_tokenizer  # noqa: E402
from src.common.codabench_packager import package_submission  # noqa: E402
from src.phase_04.data import load_cases, load_split  # noqa: E402
from src.phase_04.ensemble import (SUBMITTED_THRESHOLD, SUBMITTED_WEIGHTS, class_scores, rank_blend,  # noqa: E402
                                   read_probabilities, to_prediction_list)
from src.phase_04.hlg_model import load_trainable_state  # noqa: E402
from train import CaseDataset, build_model, collate_cases, predict_probabilities  # noqa: E402


def parse_pairs(pairs, what):
    """["name=path", ...] -> {name: path}, keeping the order given."""
    out = {}
    for item in pairs:
        if "=" not in item:
            raise SystemExit(f"{what} must look like name=path, got {item!r}")
        name, value = item.split("=", 1)
        out[name] = value
    return out


def run_model(args):
    """Score cases with a trained HLG checkpoint and write labels and probabilities."""
    device = torch.device(args.device)
    amp_dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device.type == "cuda" else None
    model = build_model(args.base_checkpoint, device)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    missing = load_trainable_state(model, saved["model_state"])
    if missing:
        # The checkpoint from the original run has no adapter weights (see
        # trainable_state_dict in src/phase_04/hlg_model.py), so the adapters
        # stay at their zero start and the scores differ from the submitted run.
        print(f"[warning] the checkpoint lacks {len(missing)} trained weights, e.g. {missing[0]}; "
              "they keep their initial values, so these scores are not the trained model's.")
    threshold = args.threshold if args.threshold is not None else float(saved.get("threshold", 0.5))

    cases, windows = load_split("input", args.cases, args.labelled, load_tokenizer(args.tokenizer), limit=args.limit)
    loader = DataLoader(CaseDataset(windows), batch_size=args.batch_size, collate_fn=collate_cases)
    probs = predict_probabilities(model, loader, device, amp_dtype)
    preds = (probs >= threshold).astype(int)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_csv)), exist_ok=True)
    with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "prob_class_1", "predicted_label"])
        writer.writerows([c["id"], f"{pr:.6f}", int(y)] for c, pr, y in zip(cases, probs, preds))
    print(f"Wrote {len(cases):,} probabilities to {args.output_csv} (threshold {threshold:.3f})")
    if args.labelled:
        s = class_scores([c["label"] for c in cases], preds)
        print(f"macro-F1 {s['macro_f1']:.4f} | accuracy {s['accuracy']:.4f}")


def run_blend(args):
    """Rank-average several models' probabilities (weights default to the submitted blend's) and threshold them."""
    weights = {k: float(v) for k, v in parse_pairs(args.weights, "--weights").items()} if args.weights \
        else dict(SUBMITTED_WEIGHTS)
    members = parse_pairs(args.member, "--member")
    if set(members) != set(weights):
        raise SystemExit(f"--member names {sorted(members)} must match the weights {sorted(weights)}")

    if args.dev_member:
        dev_cases = load_cases(args.dev_cases, labelled=True)
        dev_ids = [c["id"] for c in dev_cases]
        dev_paths = parse_pairs(args.dev_member, "--dev_member")
        dev_probs = {name: read_probabilities(dev_paths[name], dev_ids) for name in weights}
        dev_pred = (rank_blend(dev_probs, weights) >= args.threshold).astype(int)
        s = class_scores([c["label"] for c in dev_cases], dev_pred)
        print(f"Dev ({len(dev_ids)} cases, weights and threshold tuned on dev): "
              f"macro-F1 {s['macro_f1']:.4f} | accuracy {s['accuracy']:.4f}")

    cases = load_cases(args.cases, labelled=False)
    ids = [c["id"] for c in cases]
    probs = {name: read_probabilities(members[name], ids) for name in weights}
    labels = (rank_blend(probs, weights) >= args.threshold).astype(int)
    predictions = to_prediction_list(ids, labels)
    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2)
    print(f"Wrote {len(predictions):,} predictions to {args.output_file} "
          f"({int(labels.sum()):,} allowed, {len(labels) - int(labels.sum()):,} dismissed)")
    if args.output_zip:
        package_submission(predictions, args.output_zip, filename_inside_zip="prediction.json")


def main():
    """Run one of the two modes: model (one checkpoint) or blend (several probability files)."""
    p = argparse.ArgumentParser(description="Phase 4 predictions")
    sub = p.add_subparsers(dest="mode", required=True)

    m = sub.add_parser("model", help="score cases with a trained HLG checkpoint")
    m.add_argument("--checkpoint", required=True)
    m.add_argument("--base_checkpoint", required=True, help="Phase 1 full-attention (V1) model")
    m.add_argument("--cases", default=os.path.join("data", "phase_04", "test.json"))
    m.add_argument("--labelled", action="store_true", help="the cases have labels (dev): also print scores")
    m.add_argument("--limit", type=int, default=None, help="score only the first N cases")
    m.add_argument("--threshold", type=float, default=None, help="default: the dev-tuned one saved in the checkpoint")
    m.add_argument("--tokenizer", default=None)
    m.add_argument("--batch_size", type=int, default=8)
    m.add_argument("--output_csv", default=os.path.join("results", "phase_04", "rebuilt", "test_probabilities.csv"))
    m.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    b = sub.add_parser("blend", help="rank-average several models' probabilities")
    b.add_argument("--cases", default=os.path.join("data", "phase_04", "test.json"), help="sets the output order")
    b.add_argument("--member", nargs="+", required=True, help="name=path, one per model (.csv or .npy)")
    b.add_argument("--weights", nargs="*", default=None, help="name=weight (default: the submitted weights)")
    b.add_argument("--threshold", type=float, default=SUBMITTED_THRESHOLD)
    b.add_argument("--dev_cases", default=os.path.join("data", "phase_04", "dev.json"))
    b.add_argument("--dev_member", nargs="*", default=None, help="name=path of each model's dev probabilities")
    b.add_argument("--output_file", default=os.path.join("results", "phase_04", "rebuilt", "prediction.json"))  # results/phase_04/prediction.json is the archived submission
    b.add_argument("--output_zip", default=None)

    args = p.parse_args()
    run_model(args) if args.mode == "model" else run_blend(args)


if __name__ == "__main__":
    main()
