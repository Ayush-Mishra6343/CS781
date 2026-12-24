"""Phase 3: label every sentence with one or more trained taggers.

  python scripts/phase_03/infer.py --base_checkpoint v1_model.pt --data_dir data/phase_03 \
      --checkpoints phase3_context.pt phase3_continue.pt phase3_refit.pt \
      --output_file results/phase_03/rebuilt/prediction.json --output_zip results/phase_03/rebuilt/submission.zip

With several checkpoints the roles are decided by majority vote, and a
three-way disagreement keeps the first checkpoint's role (src/phase_03/vote.py).
The submitted file is this vote with the context, continued and refit
taggers in that order. Writes prediction.json ({document id: [role, ...]},
the Codabench format, CL documents first) and each model's own roles beside
it (<output name>_by_model.json). Use --split dev to score on the dev split.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)
from src.common.codabench_packager import package_submission  # noqa: E402
from src.phase_03.context_model import load_context_checkpoint, predict_documents  # noqa: E402
from src.phase_03.data import DOMAINS, load_label_vocab, load_splits  # noqa: E402
from src.phase_03.features import feature_loader  # noqa: E402
from src.phase_03.metrics import scores  # noqa: E402
from src.phase_03.vote import vote_documents  # noqa: E402


def check_complete(predictions, docs_by_domain):
    """Every document predicted, with one role per sentence."""
    expected = {d["id"]: len(d["sentences"]) for docs in docs_by_domain.values() for d in docs}
    if set(predictions) != set(expected):
        raise ValueError("the predictions and the input have different documents")
    for doc_id, n in expected.items():
        if len(predictions[doc_id]) != n:
            raise ValueError(f"{doc_id}: {len(predictions[doc_id])} roles for {n} sentences")


def main():
    """Compute (or load cached) V1 sentence vectors, run each tagger, vote when there are several, and write the roles."""
    p = argparse.ArgumentParser(description="Phase 3: rhetorical roles from trained taggers")
    p.add_argument("--checkpoints", nargs="+", required=True, help="one or more taggers; ties go to the first")
    p.add_argument("--base_checkpoint", required=True, help="the Phase 1 V1 model the taggers were trained on")
    p.add_argument("--data_dir", default=os.path.join("data", "phase_03"))
    p.add_argument("--split", default="test", choices=["test", "dev", "train"])
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--cache_dir", default=os.path.join("data", "phase_03", "features"))
    p.add_argument("--no_amp", action="store_true", help="vectors in full precision (see train.py)")
    p.add_argument("--output_file", default=os.path.join("results", "phase_03", "rebuilt", "prediction.json"))  # results/phase_03/submission.zip is the archived submission
    p.add_argument("--output_zip", default=None, help="also package prediction.json for Codabench")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    device = torch.device(args.device)

    label_to_id = load_label_vocab(args.data_dir)
    id_to_label = {i: role for role, i in label_to_id.items()}
    load = feature_loader(args.base_checkpoint, args.tokenizer, args.cache_dir, device, not args.no_amp)
    docs = load(load_splits(args.data_dir, args.split, label_to_id), args.split)
    labelled = all(d["labels"] is not None for domain in DOMAINS for d in docs[domain])

    names = [Path(path).name for path in args.checkpoints]
    if len(set(names)) < len(names):  # e.g. run_a/best.pt and run_b/best.pt: tell them apart by the whole path
        names = args.checkpoints
    if len(set(names)) < len(names):
        raise SystemExit("--checkpoints lists the same file more than once")
    by_model = {}
    for name, path in zip(names, args.checkpoints):
        model, saved = load_context_checkpoint(path, device)
        if saved.get("label_to_id", label_to_id) != label_to_id:
            raise SystemExit(f"{path}: its role list differs from label_vocab.json")
        roles = {}
        for domain in DOMAINS:
            for doc, ids in zip(docs[domain], predict_documents(model, docs[domain], device)):
                roles[doc["id"]] = [id_to_label[i] for i in ids]
        by_model[name] = roles

    final = by_model[names[0]] if len(names) == 1 else vote_documents([by_model[n] for n in names])
    check_complete(final, docs)

    if labelled:  # dev or train: score each model and the vote
        gold = {d: [y for doc in docs[d] for y in doc["labels"]] for d in DOMAINS}
        for name, roles in list(by_model.items()) + ([("vote", final)] if len(names) > 1 else []):
            pred = {d: [label_to_id[r] for doc in docs[d] for r in roles[doc["id"]]] for d in DOMAINS}
            s = scores(gold, pred, len(label_to_id))
            print(f"{name}: " + " | ".join(f"{d} {s[d]['macro_f1']:.4f}" for d in DOMAINS)
                  + f" | mean {s['mean_domain_macro_f1']:.4f} (macro-F1 over all 13 roles)")

    out = Path(args.output_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False, indent=2)
    with open(out.with_name(out.stem + "_by_model.json"), "w", encoding="utf-8") as f:
        json.dump({"models": names, "tie_rule": "most votes; ties go to the earliest model listed",
                   "predictions": by_model}, f, ensure_ascii=False, indent=2)
    n_sentences = sum(len(v) for v in final.values())
    print(f"wrote {out}: {len(final)} documents, {n_sentences} sentences"
          + (f", vote of {len(names)} models" if len(names) > 1 else ""))
    if args.output_zip:
        package_submission(final, args.output_zip, filename_inside_zip="prediction.json")


if __name__ == "__main__":
    main()
