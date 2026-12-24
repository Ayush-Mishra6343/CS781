"""Phase 07: Prior Case Retrieval inference.

Ranks the candidate judgments for every query and keeps the top K (7). Three
methods, each adding one step to the previous one:

  bm25        BM25 over words and word pairs (first and last 2,000 words of each judgment)
  citations   + a bonus for every case citation the query shares with the
                candidate's opening sentences
  fusion      + ranks from two fine-tuned neural retrievers (E1, E4), read from
                their prediction files (the submitted E6 system)

Example (dev split, with answers, so the score is printed):
    python scripts/phase_07/infer.py --queries dev.json --candidates dev_candidates.json \
        --method fusion --neural_preds E1_dev.json E4_dev.json --output_file preds.json

The data JSON format is {id: {"text": [sentence, ...], "relevant_candidates": [...]}}.
"""

import argparse
import json
import os
import sys
import zipfile

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)
from src.phase_07.model import FastVectorizedBM25, evaluate_retrieval, extract_all_citations, tokenize_text  # noqa: E402
from src.common.codabench_packager import package_submission  # noqa: E402

# Settings of the submitted E6 system (chosen on the dev split).
BM25_K1, BM25_B, MAX_WORDS, POOL = 1.8, 0.75, 4000, 150
CITATION_WEIGHT, HEADER_SENTENCES = 400.0, 25
DENSE_WEIGHT, DENSE_K, MISSING_RANK = 100.0, 20.0, 200
TOP10_BONUS, TOP5_BONUS = 80.0, 40.0


def _text(doc):
    text = doc.get("text", "") if isinstance(doc, dict) else doc
    return " ".join(text) if isinstance(text, list) else str(text)


def _sentences(doc):
    text = doc.get("text", []) if isinstance(doc, dict) else doc
    return text if isinstance(text, list) else [str(text)]


def load_json(path):
    """Read a JSON file, or prediction.json inside a ZIP."""
    if path.lower().endswith(".zip"):
        with zipfile.ZipFile(path) as zf:
            return json.loads(zf.read("prediction.json").decode("utf-8"))
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def rank(queries, candidates, method="fusion", neural_preds=(), top_k=7, log=print):
    """BM25 picks 150 candidates per query; methods citations/fusion add 400 per citation shared by the query
    and the candidate's first 25 sentences, and fusion also adds a bonus from two dense retrievers' ranks."""
    bm25 = FastVectorizedBM25(k1=BM25_K1, b=BM25_B)
    bm25.fit({cid: tokenize_text(_text(c), max_tokens=MAX_WORDS) for cid, c in candidates.items()})

    use_cits = method in ("citations", "fusion")
    if use_cits:
        cand_cits = {cid: extract_all_citations(" ".join(_sentences(c)[:HEADER_SENTENCES])) for cid, c in candidates.items()}
    neural = [load_json(p) for p in neural_preds] if method == "fusion" else []
    if method == "fusion" and len(neural) != 2:
        raise ValueError("--method fusion needs two --neural_preds files (E1 and E4).")
    for path, preds in zip(neural_preds, neural):
        missing = [qid for qid in queries if qid not in preds]
        if missing:  # the files of another split would silently give the citations ranking
            raise ValueError(f"{path} has no ranking for {len(missing)} of the {len(queries)} queries, e.g. {missing[0]}")

    predictions = {}
    for qid, q in queries.items():
        hits = bm25.search(tokenize_text(_text(q), max_tokens=MAX_WORDS), top_k=POOL, exclude_id=qid)
        if method == "bm25":
            ranked = [cid for cid, _ in hits]
        else:
            q_cits = extract_all_citations(_text(q))
            ranks = [{cid: r for r, cid in enumerate(p.get(qid, []), 1)} for p in neural]
            scored = []
            for cid, score in hits:
                score += CITATION_WEIGHT * len(q_cits & cand_cits.get(cid, set()))
                if neural:
                    r1, r2 = (rk.get(cid, MISSING_RANK) for rk in ranks)
                    score += DENSE_WEIGHT * 0.5 * (1.0 / (DENSE_K + r1) + 1.0 / (DENSE_K + r2))
                    if min(r1, r2) <= 10:
                        score += TOP10_BONUS
                    if min(r1, r2) <= 5:
                        score += TOP5_BONUS
                scored.append((cid, score))
            scored.sort(key=lambda x: x[1], reverse=True)
            ranked = [cid for cid, _ in scored]
        predictions[qid] = [cid for cid in ranked if cid != qid][:top_k]
    return predictions


def validate(predictions, queries, candidates, top_k):
    """Each query must get top_k distinct candidates from the pool, never itself."""
    for qid in queries:
        preds = predictions.get(qid, [])
        assert len(preds) == top_k, f"Query {qid} has {len(preds)} predictions (expected {top_k})"
        assert len(set(preds)) == top_k, f"Query {qid} has duplicate predictions"
        assert qid not in preds, f"Query {qid} retrieved itself"
        assert set(preds) <= set(candidates), f"Query {qid} has a prediction outside the candidate pool"


def main():
    """Load queries and candidates, rank, check the output, score it if labels are present, then save (and optionally zip)."""
    parser = argparse.ArgumentParser(description="Phase 07 Prior Case Retrieval inference")
    parser.add_argument("--queries", type=str, default=os.path.join("data", "phase_07", "test.json"))
    parser.add_argument("--candidates", type=str, default=os.path.join("data", "phase_07", "test_candidates.json"))
    parser.add_argument("--method", choices=["bm25", "citations", "fusion"], default="citations")
    parser.add_argument("--neural_preds", nargs="*", default=[], help="E1 and E4 prediction files (.json or submission .zip)")
    parser.add_argument("--top_k", type=int, default=7)
    parser.add_argument("--output_file", type=str, default=os.path.join("results", "phase_07", "rebuilt", "prediction.json"))  # results/phase_07/prediction.json is the archived submission
    parser.add_argument("--output_zip", type=str, default=None)
    args = parser.parse_args()
    if args.neural_preds and args.method != "fusion":  # they would be ignored
        parser.error("--neural_preds only works with --method fusion")

    print("=== CS781 Phase 07: Prior Case Retrieval ===")
    for p in (args.queries, args.candidates):
        if not os.path.exists(p):
            sys.exit(f"[ERROR] Not found: {p}\nDownload the Phase 7 data (see reproducibility/dataset_setup.md).")
    queries, candidates = load_json(args.queries), load_json(args.candidates)
    print(f"{len(queries)} queries, {len(candidates)} candidates, method={args.method}")

    predictions = rank(queries, candidates, args.method, args.neural_preds, args.top_k)
    validate(predictions, queries, candidates, args.top_k)
    print(f"Checked: {len(predictions)} queries, {args.top_k} unique candidates each, no query retrieves itself.")

    if any(isinstance(q, dict) and "relevant_candidates" in q for q in queries.values()):
        m = evaluate_retrieval(predictions, queries, k=args.top_k)
        print(f"Micro-F1@{args.top_k} = {m[f'Micro_F1@{args.top_k}']:.4f} | TP = {m['Total_TP']} | MRR = {m['MRR']:.4f}")

    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2)
    print(f"Wrote {args.output_file}")
    if args.output_zip:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_zip)), exist_ok=True)
        package_submission(predictions, args.output_zip, filename_inside_zip="prediction.json")
        print(f"Wrote {args.output_zip}")


if __name__ == "__main__":
    main()
