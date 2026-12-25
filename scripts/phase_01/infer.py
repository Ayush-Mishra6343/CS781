"""Phase 01: generate legal-text continuations with a trained HybridLegalLM.

One prompt:
    python scripts/phase_01/infer.py --checkpoint path/to/hybrid_model.pt \
        --prompt "The appellant was convicted under Section 302 and"

A whole test file ({id: {"text": prompt}}), written in the Codabench format:
    python scripts/phase_01/infer.py --checkpoint path/to/hybrid_model.pt \
        --test_file test.json --output_file prediction.json --output_zip submission.zip

Sampling follows the notebook: temperature 0.7, top-k 50, top-p 0.95,
repetition penalty 1.1, up to 128 words / 384 tokens.
"""

import argparse
import json
import os
import sys

import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)
from src.phase_01.model import generate, load_checkpoint  # noqa: E402
from src.phase_05.tokenizer import load_phase1_tokenizer  # noqa: E402
from src.common.codabench_packager import package_submission  # noqa: E402


def _resolve(path):
    if path and not os.path.exists(path) and os.path.exists(os.path.join(REPO, path)):
        return os.path.join(REPO, path)
    return path


def main():
    """Load the model and tokenizer and continue --prompt (the text is printed) or every prompt in --test_file;
    --output_file saves the texts and --output_zip zips them."""
    parser = argparse.ArgumentParser(description="Phase 01: legal LM continuation")
    parser.add_argument("--checkpoint", type=str, required=True, help="Phase 1 checkpoint (.pt)")
    parser.add_argument("--tokenizer", type=str, default=os.path.join("checkpoints", "bpe_en_25k.json"))
    parser.add_argument("--prompt", type=str, default="In the High Court of Judicature, it is hereby ordered that")
    parser.add_argument("--test_file", type=str, default=None, help="JSON of prompts {id: {'text': ...}}")
    parser.add_argument("--limit", type=int, default=None, help="Only the first N prompts of --test_file")
    parser.add_argument("--max_new_tokens", type=int, default=384)
    parser.add_argument("--target_words", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_file", type=str, default=None)
    parser.add_argument("--output_zip", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.test_file and not (args.output_file or args.output_zip):  # the texts would be thrown away
        parser.error("--test_file needs --output_file or --output_zip")

    ckpt_path = _resolve(args.checkpoint)
    if not os.path.exists(ckpt_path):
        sys.exit(f"[ERROR] Checkpoint not found: {args.checkpoint} (the trained weights are not published; checkpoints/README.md lists them)")
    model, cfg, _ = load_checkpoint(ckpt_path, device=args.device)
    tokenizer = load_phase1_tokenizer(_resolve(args.tokenizer))
    kind = "hybrid" if len(cfg.global_layers) < cfg.n_layer else "full"
    print(f"Loaded {os.path.basename(ckpt_path)}: {sum(p.numel() for p in model.parameters()):,} parameters, {kind} attention")

    torch.manual_seed(args.seed)
    settings = dict(max_new_tokens=args.max_new_tokens, target_words=args.target_words,
                    temperature=args.temperature, device=args.device)

    if args.test_file:
        with open(_resolve(args.test_file), "r", encoding="utf-8") as f:
            prompts = json.load(f)
        items = list(prompts.items())[: args.limit] if args.limit else list(prompts.items())
        predictions = {}
        for i, (pid, rec) in enumerate(items, 1):
            text = rec.get("text", "") if isinstance(rec, dict) else str(rec)
            predictions[str(pid)] = {"text": generate(model, tokenizer, text, **settings)}
            if i % 50 == 0 or i == len(items):
                print(f"  {i}/{len(items)} prompts done")
    else:
        continuation = generate(model, tokenizer, args.prompt, **settings)
        print(f"\nPrompt:       {args.prompt}\nContinuation: {continuation}")
        predictions = {"prompt": {"text": continuation}}

    if args.output_file:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
        with open(args.output_file, "w", encoding="utf-8") as f:
            json.dump(predictions, f, ensure_ascii=False, indent=2)
        print(f"Wrote {args.output_file}")
    if args.output_zip:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_zip)), exist_ok=True)
        package_submission(predictions, args.output_zip, filename_inside_zip="prediction.json")
        print(f"Wrote {args.output_zip}")


if __name__ == "__main__":
    main()
