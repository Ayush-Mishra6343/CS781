r"""Phase 6: write a headnote (summary) for each judgment, the way the submitted run did.

Three stages; the first two are cached, so a rerun only does what is missing:
  1. evidence  V2 with its trained adapters drafts a summary from the packed judgment,
               and evidence.py files the draft under nine headings
  2. headnote  plain V1 (the Phase 1 model, not trained for Phase 6) continues the prompt
               "judgment + evidence + FINAL HEADNOTE:" for up to 260 tokens, greedily
  3. clean-up  clean_headnote; with --apply_manual_edits also the six hand edits that
               were made to the submitted file (see src/phase_06/cleaning.py)

  python scripts/phase_06/infer.py --data_file test.json --v1_checkpoint v1_model.pt \
      --v2_checkpoint v2_model.pt --adapters checkpoints/phase_06/phase6_v2_evidence_lora.pt \
      --output_zip results/phase_06/rebuilt/submission.zip

The submitted file can be rebuilt from the submitted run's cached stage-2 output (no models
needed, but that file is not in this repository):
  python scripts/phase_06/infer.py --data_file test.json --raw_file pure_finetuned_raw.json --apply_manual_edits

With --split val (on the training file) it writes headnotes for the held-out validation
judgments, which evaluate.py can score.

The caches sit next to the output (<name>_evidence.json, <name>_raw.json) and are saved
every 10 judgments, so an interrupted run resumes. After changing a model, delete them
or choose a new --output_file, or the old outputs are reused.
"""

import argparse
import json
import os
import sys
import time
import zipfile

import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)
from src.phase_06.cleaning import apply_manual_edits, clean_headnote, defects  # noqa: E402
from src.phase_06.data import load_records, split_train_val  # noqa: E402
from src.phase_06.evidence import extract_evidence  # noqa: E402
from src.phase_06.generation import trim_to_last_sentence, v1_generate  # noqa: E402
from src.phase_06.packing import pack_lead_tail  # noqa: E402
from src.phase_06.prompt import build_prompt  # noqa: E402
from src.phase_06.tokenizer import load_phase1_tokenizer  # noqa: E402

OUT_DIR = os.path.join("results", "phase_06", "rebuilt")  # results/phase_06/prediction.json is the archive


def parse_args():
    """Command-line options."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_file", required=True, help="JSON list of {id, document[, summary]}")
    p.add_argument("--split", choices=["all", "val"], default="all", help="val: the held-out 10%% of a training file")
    p.add_argument("--limit", type=int, default=None, help="only the first N judgments")
    p.add_argument("--v1_checkpoint", default=None, help="the Phase 1 V1 model (stage 2)")
    p.add_argument("--v2_checkpoint", default=None, help="the Phase 1 V2 model (stage 1)")
    p.add_argument("--adapters", default=None, help="V2 adapters from train.py (stage 1)")
    p.add_argument("--tokenizer", default=None, help="BPE vocabulary (default: checkpoints/bpe_en_25k.json)")
    p.add_argument("--evidence_file", default=None, help="stage-1 cache, {id: evidence} (default: next to the output)")
    p.add_argument("--raw_file", default=None, help="stage-2 cache, {id: raw headnote} (default: next to the output)")
    p.add_argument("--output_file", default=os.path.join(OUT_DIR, "prediction.json"))
    p.add_argument("--output_zip", default=None, help="also package prediction.json for Codabench")
    p.add_argument("--apply_manual_edits", action="store_true", help="apply the six hand edits of the submitted file")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def read_json(path):
    """Load a cache file, or an empty dict if it doesn't exist yet."""
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def write_json(path, data):
    """Save a dict as indented UTF-8 JSON, creating the folder if needed."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    # Same format as the submitted file: text mode, so Windows writes CRLF line endings as it did.
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def run_evidence(records, evidence, args, tokenizer):
    """Stage 1 for the judgments that have no cached evidence yet."""
    from src.phase_06.lora import add_lora_to_v2, load_adapters
    from src.phase_06.v2_model import load_v2_checkpoint
    if not (args.v2_checkpoint and args.adapters):
        sys.exit(f"{len(records)} judgments have no headnote in {args.raw_file} and no evidence in {args.evidence_file}; "
                 "stage 1 needs --v2_checkpoint and --adapters to write it")
    model = load_v2_checkpoint(args.v2_checkpoint, device=args.device)
    saved = torch.load(args.adapters, map_location=args.device, weights_only=True)
    add_lora_to_v2(model, rank=saved.get("rank", 32), alpha=saved.get("alpha", 64.0), dropout=0.0)
    print(f"Stage 1: V2 with {load_adapters(model, saved['adapter_state_dict'])} adapter tensors; "
          f"{len(records)} judgments to read")
    model.eval()
    start = time.time()
    for i, r in enumerate(records, 1):
        evidence[r["id"]] = extract_evidence(model, tokenizer, r["document"])
        if i % 10 == 0 or i == len(records):
            write_json(args.evidence_file, evidence)
            print(f"  evidence {i}/{len(records)} ({time.time() - start:.0f}s)", flush=True)
    del model
    torch.cuda.empty_cache()


def run_headnotes(records, evidence, raw, args, tokenizer):
    """Stage 2 for the judgments that have no cached raw headnote yet."""
    from src.phase_01.model import load_checkpoint
    if not args.v1_checkpoint:
        sys.exit("stage 2 needs --v1_checkpoint (or a --raw_file that covers every judgment)")
    model = load_checkpoint(args.v1_checkpoint, device=args.device)[0]
    print(f"Stage 2: V1 writes {len(records)} headnotes")
    start = time.time()
    for i, r in enumerate(records, 1):
        packed = pack_lead_tail(r["document"], tokenizer, max_tokens=500, lead_ratio=0.67)
        prompt = build_prompt(packed, evidence[r["id"]], tokenizer, max_prompt_tokens=720)
        tokens = tokenizer.encode(prompt, add_bos=True, add_eos=False)[:720]
        text = v1_generate(model, tokens, tokenizer, max_new_tokens=260, repetition_penalty=1.12, no_repeat_ngram_size=3)
        raw[r["id"]] = trim_to_last_sentence(text)
        if i % 10 == 0 or i == len(records):
            write_json(args.raw_file, raw)
            print(f"  headnotes {i}/{len(records)} ({time.time() - start:.0f}s)", flush=True)
    del model
    torch.cuda.empty_cache()


def main():
    """Pick the judgments, run the stages that have no cached output, clean up, and write (and optionally zip) the headnotes."""
    args = parse_args()
    stem = os.path.splitext(os.path.basename(args.output_file))[0]
    out_dir = os.path.dirname(os.path.abspath(args.output_file))
    args.evidence_file = args.evidence_file or os.path.join(out_dir, f"{stem}_evidence.json")
    args.raw_file = args.raw_file or os.path.join(out_dir, f"{stem}_raw.json")

    records = load_records(args.data_file)
    if args.split == "val":
        records = split_train_val(records)[1]
    records = records[:args.limit] if args.limit else records
    if not records:
        sys.exit(f"{args.data_file}: no judgments to write for (--split val needs a file with summaries)")
    tokenizer = load_phase1_tokenizer(args.tokenizer)

    raw = read_json(args.raw_file)
    todo = [r for r in records if r["id"] not in raw]
    if len(todo) < len(records):
        print(f"Reusing {len(records) - len(todo)} cached headnotes from {args.raw_file}")
    if todo:
        evidence = read_json(args.evidence_file)
        missing = [r for r in todo if r["id"] not in evidence]
        if len(missing) < len(todo):
            print(f"Reusing {len(todo) - len(missing)} cached evidence blocks from {args.evidence_file}")
        if missing:
            run_evidence(missing, evidence, args, tokenizer)
        run_headnotes(todo, evidence, raw, args, tokenizer)
    else:
        print(f"All {len(records)} raw headnotes found in {args.raw_file}; skipping stages 1 and 2")

    # Stage 3: clean-up, in the order of the data file (the submitted file's order).
    predictions = {r["id"]: clean_headnote(raw[r["id"]]) for r in records}
    flagged = {k: d for k, v in predictions.items() if (d := defects(v))}
    for k, d in flagged.items():
        print(f"  note: headnote {k}: {', '.join(d)}")
    if args.apply_manual_edits:
        print(f"Applied the hand edits to {len(apply_manual_edits(predictions))} headnotes")
    write_json(args.output_file, predictions)
    words = sorted(len(v.split()) for v in predictions.values())
    print(f"Wrote {len(predictions)} headnotes to {args.output_file} "
          f"(words: min {words[0]}, median {words[len(words) // 2]}, max {words[-1]})")
    if args.output_zip:  # zip the file as written (the shared packager would re-encode it)
        os.makedirs(os.path.dirname(os.path.abspath(args.output_zip)), exist_ok=True)
        with zipfile.ZipFile(args.output_zip, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(args.output_file, arcname="prediction.json")
        print(f"Packaged {args.output_zip}")


if __name__ == "__main__":
    main()
