"""Phase 3: train a rhetorical-role tagger on frozen Phase 1 sentence vectors.

  python scripts/phase_03/train.py --recipe context \
      --base_checkpoint v1_model.pt --data_dir data/phase_03

The submitted vote combines three taggers of the same shape, made by three
recipes from the notebooks:

  context   a fresh tagger on the training split; keeps its best dev epoch
            (up to 12 epochs, learning rate 1e-3, stops after 3 without a gain)
  continue  starts from a trained tagger (--init_checkpoint) at learning rate
            5e-5 for up to 4 epochs, and keeps the result only if the dev score
            rises by at least 0.01 with neither domain falling more than 0.01
  refit     a fresh tagger on train+dev for a fixed 11 epochs (learning rate
            8e-4), the median best epoch of the notebook's five-fold
            cross-validation; it has no held-out data left to score on

Step 1 runs the frozen Phase 1 model once over every sentence and caches the
vectors in --cache_dir (about a minute on a laptop GPU). Step 2 trains the
small tagger on them, which takes seconds per epoch. Writes
<output_dir>/phase3_<recipe>.pt and a training history beside it.
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)
from src.phase_03.context_model import ContextBiLSTM, load_context_checkpoint  # noqa: E402
from src.phase_03.data import DOMAINS, load_label_vocab, load_splits  # noqa: E402
from src.phase_03.features import feature_loader  # noqa: E402
from src.phase_03.training import class_weights, evaluate, sampled_pairs, shuffled_pairs, train  # noqa: E402

# Each recipe's settings, taken from its notebook. seed_offset sets the order of
# the document pairs (seed + offset + epoch); init_offset seeds the dropout.
RECIPES = {
    "context": dict(epochs=12, lr=1e-3, patience=3, pairs=sampled_pairs, seed_offset=1000, init_offset=0),
    "continue": dict(epochs=4, lr=5e-5, patience=2, pairs=sampled_pairs, seed_offset=7100, init_offset=8801),
    "refit": dict(epochs=11, lr=8e-4, patience=None, pairs=shuffled_pairs, seed_offset=9999, init_offset=9999),
}
WEIGHT_DECAY = 1e-3
MIN_DEV_GAIN = 0.01    # continue: the smallest dev gain that replaces the starting model
MAX_DOMAIN_DROP = 0.01  # continue: and neither domain may fall by more than this


def seed_everything(seed):
    """Fix every random number generator, so a run repeats."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    """Train one tagger with the chosen recipe on cached V1 sentence vectors, keep the best dev epoch (refit: the last), and save it."""
    p = argparse.ArgumentParser(description="Phase 3: train a rhetorical-role tagger")
    p.add_argument("--recipe", choices=sorted(RECIPES), default="context")
    p.add_argument("--base_checkpoint", required=True, help="the Phase 1 V1 model, e.g. v1_model.pt")
    p.add_argument("--init_checkpoint", default=None, help="continue: the tagger to start from")
    p.add_argument("--data_dir", default=os.path.join("data", "phase_03"))
    p.add_argument("--tokenizer", default=None, help="BPE vocabulary (default: checkpoints/bpe_en_25k.json)")
    p.add_argument("--cache_dir", default=os.path.join("data", "phase_03", "features"))
    p.add_argument("--output_dir", default=os.path.join("checkpoints", "phase_03"))
    p.add_argument("--epochs", type=int, default=None, help="override the recipe's (maximum) epochs")
    p.add_argument("--lr", type=float, default=None, help="override the recipe's learning rate")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_amp", action="store_true", help="compute the vectors in full precision "
                   "(the notebooks used bfloat16; cached separately)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    recipe = dict(RECIPES[args.recipe])
    recipe["epochs"] = args.epochs or recipe["epochs"]
    recipe["lr"] = args.lr or recipe["lr"]
    if args.recipe == "continue" and not args.init_checkpoint:
        p.error("--recipe continue needs --init_checkpoint")
    if args.init_checkpoint and args.recipe != "continue":  # it would be ignored
        p.error("--init_checkpoint only works with --recipe continue")
    device = torch.device(args.device)

    label_to_id = load_label_vocab(args.data_dir)
    n_labels = len(label_to_id)
    load = feature_loader(args.base_checkpoint, args.tokenizer, args.cache_dir, device, not args.no_amp)
    train_docs = load(load_splits(args.data_dir, "train", label_to_id), "train")
    dev_docs = load(load_splits(args.data_dir, "dev", label_to_id), "dev")
    for domain in DOMAINS:
        print(f"{domain}: {len(train_docs[domain])} training and {len(dev_docs[domain])} dev documents")

    seed_everything(args.seed + recipe["init_offset"])
    start_score, start_metrics, saved_weights = None, None, None
    if args.recipe == "continue":
        model, init = load_context_checkpoint(args.init_checkpoint, device)
        if init.get("label_to_id", label_to_id) != label_to_id:
            raise SystemExit("--init_checkpoint uses a different role list from label_vocab.json")
        start_metrics = evaluate(model, dev_docs, device, n_labels)
        start_score = start_metrics["mean_domain_macro_f1"]
        print(f"starting model: dev mean macro-F1 {start_score:.4f}")
        recorded = init.get("selection_score")
        if recorded is not None and abs(recorded - start_score) > 0.005:
            print(f"WARNING: the checkpoint recorded {recorded:.4f}; the vectors may differ from its own run")
        saved_weights = init.get("training_config", {}).get("class_weights")
        start_state = {k: v.clone() for k, v in model.state_dict().items()}
    else:
        model = ContextBiLSTM(input_dim=train_docs["CL"][0]["features"].shape[1], n_labels=n_labels).to(device)

    if args.recipe == "refit":  # train on everything labelled
        fit_docs = {d: train_docs[d] + dev_docs[d] for d in DOMAINS}
        selection_docs = None
    else:
        fit_docs, selection_docs = train_docs, dev_docs
    # continue keeps the starting model's weights, as its notebook did
    weights = torch.tensor(saved_weights) if saved_weights else class_weights(fit_docs, n_labels)
    print("role weights:", {role: round(float(weights[i]), 3) for role, i in label_to_id.items()})

    history, best_epoch, best_metrics = train(
        model, fit_docs, weights, epochs=recipe["epochs"], lr=recipe["lr"], weight_decay=WEIGHT_DECAY,
        pairs=recipe["pairs"], seed=args.seed + recipe["seed_offset"], device=device, n_labels=n_labels,
        dev_docs=selection_docs, patience=recipe["patience"], start_score=start_score)

    accepted = None
    if args.recipe == "continue":
        accepted = (best_epoch > 0 and best_metrics["mean_domain_macro_f1"] >= start_score + MIN_DEV_GAIN
                    and all(best_metrics[d]["macro_f1"] >= start_metrics[d]["macro_f1"] - MAX_DOMAIN_DROP
                            for d in DOMAINS))
        if not accepted:
            model.load_state_dict(start_state)
            best_metrics = start_metrics
        print("continued model accepted" if accepted else "no large enough gain: keeping the starting model")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"phase3_{args.recipe}.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "label_to_id": label_to_id,
        "id_to_label": {i: role for role, i in label_to_id.items()},
        "recipe": args.recipe,
        "best_epoch": best_epoch,
        "dev_metrics": best_metrics,
        "selection_score": None if best_metrics is None else best_metrics["mean_domain_macro_f1"],
        "candidate_accepted": accepted,
        "training_config": {"class_weights": weights.tolist(), "learning_rate": recipe["lr"],
                            "max_epochs": recipe["epochs"], "weight_decay": WEIGHT_DECAY, "seed": args.seed,
                            "base_checkpoint": Path(args.base_checkpoint).name,
                            "init_checkpoint": Path(args.init_checkpoint).name if args.init_checkpoint else None},
    }, out_path)
    with open(out_dir / f"phase3_{args.recipe}_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    if best_metrics is not None:
        print(f"dev macro-F1: " + " | ".join(f"{d} {best_metrics[d]['macro_f1']:.4f}" for d in DOMAINS)
              + f" | mean {best_metrics['mean_domain_macro_f1']:.4f} (epoch {best_epoch})")
    else:
        print("refit used the dev split for training, so it has no dev score")
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
