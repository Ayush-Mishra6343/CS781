"""Phase 5: predict the statutes of new cases with a trained model.

  python scripts/phase_05/infer.py --checkpoint checkpoints/phase_05/hlg_lsi_best.pt \
      --base_checkpoint v1_model.pt --input_file data/phase_05/test.json \
      --output_file results/phase_05/rebuilt/prediction.json --output_zip results/phase_05/rebuilt/submission.zip

Writes prediction.json ([{"id": ..., "pred": [statute ids]}], the Codabench
format) and the probabilities beside it (<output name>_probabilities.npy).
A statute is predicted when its probability reaches the threshold saved in the
checkpoint (picked on dev during training) or --threshold. Add --labelled to
score a labelled input such as the dev file.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import score  # noqa: E402  (scripts/phase_05/evaluate.py)
from train import build_model, make_loader, predict_probabilities  # noqa: E402  (scripts/phase_05/train.py)
from src.common.bpe_tokenizer import load_tokenizer  # noqa: E402
from src.common.codabench_packager import package_submission  # noqa: E402
from src.common.trainable_state import load_trainable_state  # noqa: E402
from src.phase_05.evaluate import format_predictions  # noqa: E402
from src.phase_05.windows import load_split  # noqa: E402


def main():
    """Rebuild the model (frozen V1 plus trained weights), score every case, and write the statutes above the threshold."""
    p = argparse.ArgumentParser(description="Phase 5: statute predictions from a trained checkpoint")
    p.add_argument("--checkpoint", required=True, help="hlg_lsi_best.pt from scripts/phase_05/train.py")
    p.add_argument("--base_checkpoint", required=True, help="the Phase 1 V1 model the checkpoint was trained on")
    p.add_argument("--input_file", default=os.path.join("data", "phase_05", "test.json"))
    p.add_argument("--labelled", action="store_true", help="the input has labels: also print the official scores")
    p.add_argument("--threshold", type=float, default=None, help="default: the one saved in the checkpoint")
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--cache_dir", default=None, help="keep the token windows here (input_windows.npz), for another run on the same file")
    p.add_argument("--limit", type=int, default=None, help="only the first N cases (quick checks)")
    p.add_argument("--output_file", default=os.path.join("results", "phase_05", "rebuilt", "prediction.json"))  # results/phase_05/prediction.json is the archived submission
    p.add_argument("--output_zip", default=None, help="also package prediction.json for Codabench")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    device = torch.device(args.device)

    # Rebuild the model: frozen Phase 1 weights, then the trained adapter/head weights on top.
    model = build_model(args.base_checkpoint, device)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    state = saved["model_state"] if "model_state" in saved else saved["model_state_dict"]
    missing = load_trainable_state(model, state)
    if missing:
        print(f"WARNING: the checkpoint has no weights for {len(missing)} trained tensors "
              f"(e.g. {missing[0]}); those keep their untrained starting values.")
    threshold = args.threshold if args.threshold is not None else saved.get("threshold")
    if threshold is None:
        raise SystemExit("The checkpoint stores no threshold; pass --threshold.")

    data = load_split("input", args.input_file, load_tokenizer(args.tokenizer), args.labelled, args.cache_dir,
                      args.limit)
    probs = predict_probabilities(model, make_loader(data, 16), device, use_amp=device.type == "cuda")
    predictions = format_predictions(data["ids"], probs, thresholds=threshold)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(predictions, f)
    np.save(os.path.splitext(args.output_file)[0] + "_probabilities.npy", probs)
    print(f"Wrote {len(predictions):,} predictions (threshold {threshold:.2f}) to {args.output_file}")
    if args.output_zip:
        package_submission(predictions, args.output_zip, filename_inside_zip="prediction.json")  # prints its path

    if args.labelled:
        truth = {i: sorted(np.flatnonzero(row).tolist()) for i, row in zip(data["ids"], data["targets"])}
        for key, value in score(truth, predictions, num_labels=probs.shape[1]).items():
            print(f"{key:>24}: {value:.6f}" if isinstance(value, float) else f"{key:>24}: {value}")


if __name__ == "__main__":
    main()
