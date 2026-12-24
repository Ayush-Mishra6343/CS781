r"""Phase 2: tag judgments with a trained character-level NER model.

Input:  a {doc_id: text} JSON file, such as the test fold fold3-text.json.
Output: prediction.json, {doc_id: [[start, end, label], ...]}, the format the
        course's Codabench scorer expects; --output_zip also packs it for upload.

Steps: cut each document into the same 1,024-token windows used in training,
score every character, blend overlapping windows, subtract the label biases
chosen on validation (unless --no_calibration), and read off the spans.
See src/phase_02/decoding.py for the details.

Example:
  python scripts/phase_02/infer.py --checkpoint checkpoints/phase_02/char_boundary_best.pt \
      --text_file data/phase_02/Test/fold3-text.json --output_dir results/phase_02/rebuilt --output_zip results/phase_02/rebuilt/submission.zip
Add --gold_file to score labelled documents at the same time.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from src.common.bpe_tokenizer import load_tokenizer  # noqa: E402
from src.common.codabench_packager import package_submission  # noqa: E402
from src.phase_02.boundary_model import CharacterBoundaryNER, build_backbone  # noqa: E402
from src.phase_02.data import LABELS, check_spans, read_gold, read_texts, write_predictions  # noqa: E402
from src.phase_02.decoding import decode_documents, document_scores  # noqa: E402
from src.phase_02.metrics import format_scores, strict_span_scores  # noqa: E402
from src.phase_02.windows import WINDOW_OVERLAP, WINDOW_TOKENS, OffsetTokenizer, build_windows  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Phase 2: tag legal entities with a trained model")
    p.add_argument("--checkpoint", required=True, help="char_boundary_best.pt from train.py")
    p.add_argument("--text_file", required=True, help="{doc_id: text} JSON, e.g. fold3-text.json")
    p.add_argument("--output_dir", default="results/phase_02/rebuilt")  # results/phase_02/prediction.json is the archived submission
    p.add_argument("--output_zip", default=None, help="also write a Codabench zip with prediction.json inside")
    p.add_argument("--gold_file", default=None, help="score against these annotations as well")
    p.add_argument("--tokenizer", default=None, help="BPE vocabulary (default: checkpoints/bpe_en_25k.json)")
    p.add_argument("--no_calibration", action="store_true", help="ignore the saved label biases")
    p.add_argument("--biases_json", default=None, help="label biases to use instead of the saved ones")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--limit_docs", type=int, default=None, help="for quick checks")
    p.add_argument("--amp", action="store_true", help="bfloat16 mixed precision (slightly different numbers)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def load_model(path: str, device: torch.device):
    """Rebuild the model from a train.py checkpoint (or the notebook's own,
    which lacks the backbone config and biases and so uses the V1 defaults)."""
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    backbone, _ = build_backbone(config=saved.get("backbone_config", {}))
    tags = saved["bio_labels"]
    model = CharacterBoundaryNER(backbone, len(saved["char_to_id"]) + 2, len(tags), **saved.get("head_config", {}))
    model.load_state_dict(saved["model_state_dict"], strict=True)
    return model.to(device).eval(), saved


def main():
    """Load a trained tagger and its per-label score offsets, tag every document, and write the predicted spans (and a zip)."""
    args = parse_args()
    device = torch.device(args.device)
    amp_dtype = torch.bfloat16 if args.amp else None
    started = time.time()
    model, saved = load_model(args.checkpoint, device)
    tags, char_to_id = saved["bio_labels"], saved["char_to_id"]
    tag_to_id = {tag: i for i, tag in enumerate(tags)}

    if args.no_calibration:
        biases = None
    elif args.biases_json:
        with open(args.biases_json, encoding="utf-8") as handle:
            biases = json.load(handle)
    else:
        biases = saved.get("biases")
        if biases is None:
            print("Note: this checkpoint has no label biases; decoding without calibration.")
    print(f"Loaded {args.checkpoint} (epoch {saved.get('epoch')}, validation strict macro-F1 "
          f"{saved.get('val_strict_macro_f1', saved.get('val_f1'))}); biases: {biases}", flush=True)

    texts = read_texts(args.text_file)
    doc_ids = list(texts)[:args.limit_docs]
    texts = {d: texts[d] for d in doc_ids}
    tokenizer = load_tokenizer(args.tokenizer)
    windows = build_windows(doc_ids, texts, None, OffsetTokenizer(tokenizer), char_to_id, tag_to_id,
                            saved.get("window_tokens", WINDOW_TOKENS), saved.get("window_overlap", WINDOW_OVERLAP))
    scores, _ = document_scores(model, windows, {d: len(t) for d, t in texts.items()}, device, args.batch_size,
                                tokenizer.pad_token_id, len(tags), amp_dtype=amp_dtype)
    predictions = decode_documents(scores, tags, biases)
    check_spans(texts, predictions, labels=saved.get("labels", LABELS), what="predictions")

    os.makedirs(args.output_dir, exist_ok=True)
    prediction_path = os.path.join(args.output_dir, "prediction.json")
    write_predictions(predictions, prediction_path)
    print(f"Wrote {sum(map(len, predictions.values())):,} spans for {len(predictions)} documents "
          f"({len(windows)} windows) to {prediction_path} in {time.time() - started:.1f}s")
    if args.output_zip:
        with open(prediction_path, encoding="utf-8") as handle:
            package_submission(json.load(handle), args.output_zip)

    if args.gold_file:
        gold = read_gold(args.gold_file)
        missing = [d for d in doc_ids if d not in gold]
        if missing:
            raise SystemExit(f"{len(missing)} documents have no annotations in {args.gold_file}")
        print(format_scores(strict_span_scores(gold, predictions, LABELS, doc_ids)))


if __name__ == "__main__":
    main()
