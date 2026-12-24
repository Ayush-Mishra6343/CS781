"""Fast CPU checks for the Phase 2 pipeline (offsets, targets, decoding, scoring, model, scripts).

Several tests compare against small copies of the submitted notebook's
original loops, so any change to the faster versions that alters a result fails.
"""

import bisect
import contextlib
import importlib.util
import io
import json
import os
import random
import re
import sys
import tempfile
import unittest
from dataclasses import asdict
from unittest import mock

import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from src.common.bpe_tokenizer import load_tokenizer  # noqa: E402
from src.phase_01.model import HybridLegalLM, ModelConfig  # noqa: E402
from src.phase_02.boundary_model import MODEL_INPUTS, CharacterBoundaryNER, WeightedFocalLoss  # noqa: E402
from src.phase_02.data import LABELS, find_data_files, load_training_documents, read_gold, split_documents  # noqa: E402
from src.phase_02.decoding import calibrate_biases, decode_documents, document_scores, spans_from_tags  # noqa: E402
from src.phase_02.metrics import strict_span_scores  # noqa: E402
from src.phase_02.windows import (  # noqa: E402
    IGNORE_INDEX, MAX_CHAR_POSITION, OffsetTokenizer, bio_tags, build_windows, character_targets,
    collate_windows, find_conflicts, map_characters_to_tokens,
)


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"p2_{name}", os.path.join(REPO_ROOT, "scripts", "phase_02", f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TAGS = bio_tags(LABELS)
TAG_TO_ID = {tag: i for i, tag in enumerate(TAGS)}
TOKENIZER = load_tokenizer()


# ---- small copies of the notebook's original loops ------------------------------
def notebook_word_offsets(word, word_start, tokenizer):
    """The notebook's _encode_word_with_offsets: merge (id, start, end) items byte by byte."""
    items = [(4 + b, word_start + i, word_start + i + 1) for i, ch in enumerate(word) for b in ch.encode("utf-8")]
    items.append((tokenizer.word_boundary_id, None, None))
    while len(items) > 1:
        best = None
        for i in range(len(items) - 1):
            merged = tokenizer.merge_to_id.get((items[i][0], items[i + 1][0]))
            if merged is not None and (best is None or merged < best[1]):
                best = (i, merged)
        if best is None:
            break
        i, merged = best
        spans = [(item[1], item[2]) for item in items[i:i + 2] if item[1] is not None]
        items[i:i + 2] = [(merged, min(s for s, _ in spans), max(e for _, e in spans)) if spans else (merged, None, None)]
    return items


def notebook_decode(tag_ids):
    """The notebook's decode_character_bio_logits loop."""
    spans, label, start = [], None, None
    for position, tag_id in enumerate(tag_ids):
        tag = TAGS[tag_id]
        if tag.startswith("B-") or (tag.startswith("I-") and label != tag[2:]):
            if label is not None:
                spans.append((start, position, label))
            label, start = tag[2:], position
        elif tag == "O":
            if label is not None:
                spans.append((start, position, label))
            label, start = None, None
    if label is not None:
        spans.append((start, len(tag_ids), label))
    return spans


def notebook_char_map(offsets, char_start, char_end):
    """The notebook's _map_characters_to_window_tokens, with bisect for the gaps."""
    length = char_end - char_start
    token_of, position = [-1] * length, [0] * length
    for t, span in enumerate(offsets):
        if span is None:
            continue
        for char in range(max(span[0], char_start), min(span[1], char_end)):
            if token_of[char - char_start] == -1:
                token_of[char - char_start] = t
                position[char - char_start] = min(char - span[0], MAX_CHAR_POSITION - 1)
    covered = [i for i, t in enumerate(token_of) if t >= 0]
    for i in range(length):
        if token_of[i] >= 0:
            continue
        k = bisect.bisect_left(covered, i)
        left = covered[k - 1] if k > 0 else None
        right = covered[k] if k < len(covered) else None
        source = right if left is None else left if right is None else left if i - left <= right - i else right
        token_of[i], position[i] = token_of[source], position[source]
    return token_of, position


TRICKY_TEXTS = [
    "The Supreme Court of India has jurisdiction over constitutional matters.",
    "  Case No. 123/2024\n\nCounsel for the appellant appeared.  ",
    "Unicode check: न्यायालय and café, (1956) 2 SCR 286; s.302 IPC.",
    "tabs\tand multiple    spaces keep original positions; AIR1957SC503.",
]


class TestOffsets(unittest.TestCase):
    def test_offsets_match_the_notebook_and_the_ids_match_encode(self):
        encoder = OffsetTokenizer(TOKENIZER)
        for text in TRICKY_TEXTS:
            ids, offsets = encoder.encode(text)
            self.assertEqual(ids, TOKENIZER.encode(text))
            reference = [item for m in re.finditer(r"\S+", text)
                         for item in notebook_word_offsets(m.group(0), m.start(), TOKENIZER)]
            self.assertEqual(ids, [token_id for token_id, _, _ in reference])
            self.assertEqual(offsets, [None if s is None else (s, e) for _, s, e in reference])
            for span in offsets:
                if span is not None:
                    self.assertTrue(0 <= span[0] < span[1] <= len(text))
                    self.assertFalse(any(ch.isspace() for ch in text[span[0]:span[1]]))


class TestTargets(unittest.TestCase):
    def test_entity_ending_inside_a_token_keeps_exact_characters(self):
        # The notebook's own check: [4, 11) inside the token "SupremeX".
        targets = character_targets([(4, 11, "COURT")], set(), 0, 18, TAG_TO_ID)
        self.assertEqual(TAGS[targets[4]], "B-COURT")
        self.assertTrue(all(TAGS[t] == "I-COURT" for t in targets[5:11]))
        self.assertTrue(all(TAGS[t] == "O" for t in list(targets[:4]) + list(targets[11:])))

    def test_cut_and_nested_entities_are_masked(self):
        entities = [(2, 8, "DATE"), (20, 30, "COURT"), (22, 25, "JUDGE"), (40, 44, "STAT")]
        self.assertEqual(find_conflicts(entities), {1, 2})
        targets = character_targets(entities, find_conflicts(entities), 5, 42, TAG_TO_ID)  # window [5, 42)
        self.assertTrue((targets[0:3] == IGNORE_INDEX).all())     # DATE cut at the left edge
        self.assertTrue((targets[15:25] == IGNORE_INDEX).all())   # COURT and the nested JUDGE
        self.assertTrue((targets[35:37] == IGNORE_INDEX).all())   # STAT cut at the right edge
        self.assertTrue((targets[3:15] == 0).all() and (targets[25:35] == 0).all())

    def test_spaces_borrow_the_nearest_token_like_the_notebook(self):
        rng = random.Random(0)
        for _ in range(200):
            offsets, pos = [], 0
            for _ in range(rng.randint(1, 12)):
                pos += rng.randint(0, 3)
                if rng.random() < 0.15:
                    offsets.append(None)
                    continue
                width = rng.randint(1, 40)
                offsets.append((pos, pos + width))
                pos += width
            spans = [s for s in offsets if s is not None]
            if not spans:
                continue
            start, end = min(s for s, _ in spans), max(e for _, e in spans)
            token_of, position = map_characters_to_tokens(offsets, start, end)
            ref_token, ref_position = notebook_char_map(offsets, start, end)
            self.assertEqual(token_of.tolist(), ref_token)
            self.assertEqual(position.tolist(), ref_position)


class TestDecodingAndScoring(unittest.TestCase):
    def test_vectorised_decoder_matches_the_notebook_loop(self):
        rng = np.random.default_rng(0)
        for _ in range(500):
            n = int(rng.integers(0, 50))
            # mostly O with runs of tags, plus fully random sequences
            tags = rng.integers(0, len(TAGS), n) if rng.random() < 0.5 else \
                np.where(rng.random(n) < 0.6, 0, rng.integers(1, len(TAGS), n))
            self.assertEqual(spans_from_tags(tags, TAGS), notebook_decode(tags.tolist()))

    def test_metric_counts_exact_matches_and_repeats(self):
        gold = {"d": [(0, 5, "DATE"), (10, 15, "COURT")]}
        predicted = {"d": [(0, 5, "DATE"), (0, 5, "DATE"), (10, 14, "COURT")]}
        scores = strict_span_scores(gold, predicted)
        date, court = scores["per_label"]["DATE"], scores["per_label"]["COURT"]
        self.assertEqual((date["tp"], date["fp"], date["fn"]), (1, 1, 0))
        self.assertEqual((court["tp"], court["fp"], court["fn"]), (0, 1, 1))  # one character short = wrong
        self.assertAlmostEqual(scores["strict_macro_f1"], (2 / 3) / 12)

    def test_windows_are_blended_by_distance_from_the_edge(self):
        class Constant(torch.nn.Module):  # scores tag 1 with the window's first input id
            def forward(self, input_ids, char_ids, char_to_token, char_positions, char_mask):
                logits = torch.zeros(*char_ids.shape, len(TAGS))
                logits[..., 1] = input_ids[:, :1].float()
                return logits

        def window(first_id, start, length):
            return {"document_id": "d", "char_start": start, "input_ids": np.array([first_id], np.int32),
                    "char_ids": np.zeros(length, np.int32), "char_to_token": np.zeros(length, np.int16),
                    "char_positions": np.zeros(length, np.int8), "char_labels": np.zeros(length, np.int8)}

        scores, _ = document_scores(Constant(), [window(1, 0, 6), window(3, 4, 6)], {"d": 12}, torch.device("cpu"))
        w_a, w_b = 1 + 1 / 64, 1.0  # character 4: 1 from window A's edge, 0 from window B's
        self.assertAlmostEqual(float(scores["d"][4, 1]), (1 * w_a + 3 * w_b) / (w_a + w_b), places=5)
        self.assertEqual(float(scores["d"][0, 1]), 1.0)
        self.assertEqual(float(scores["d"][11, 0]), 0.0)   # uncovered: O ...
        self.assertEqual(float(scores["d"][11, 1]), -5.0)  # ... and every entity tag at -5

    def test_calibration_raises_the_bias_of_an_over_predicted_label(self):
        scores = np.zeros((40, len(TAGS)), np.float32)
        scores[:, 0] = 1.0
        for start, end, strength in ((5, 10, 3.0), (20, 25, 1.7)):  # a confident true DATE, a weak false one
            scores[start, TAG_TO_ID["B-DATE"]] = strength
            scores[start + 1:end, TAG_TO_ID["I-DATE"]] = strength
        biases, raw, calibrated = calibrate_biases({"d": scores}, {"d": [(5, 10, "DATE")]}, TAGS, log=lambda *_: None)
        self.assertEqual(biases["DATE"], 1.0)  # the smallest bias that drops the false span
        self.assertTrue(all(value == 0.0 for label, value in biases.items() if label != "DATE"))
        self.assertEqual(calibrated["per_label"]["DATE"]["f1"], 1.0)
        self.assertLess(raw["per_label"]["DATE"]["f1"], 1.0)
        self.assertEqual(decode_documents({"d": scores}, TAGS, biases)["d"], [(5, 10, "DATE")])

    def test_evaluator_rejects_malformed_predictions(self):
        evaluate = load_script("evaluate")
        for bad in ({"d": [[0.0, 5, "DATE"]]}, {"d": [[True, 5, "DATE"]]}, {"d": [[5, 5, "DATE"]]},
                    {"d": [[0, 5, "PERSON"]]}, {"d": [[0, 5]]}, {"d": "0 5 DATE"}):
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "prediction.json")
                with open(path, "w", encoding="utf-8") as handle:
                    json.dump(bad, handle)
                with self.assertRaises(SystemExit, msg=str(bad)):
                    evaluate.read_predictions(path)


TINY = ModelConfig(vocab_size=25000, n_embd=32, n_layer=2, n_head=4, n_kv_head=2, max_seq_len=64,
                   global_layers=[0, 1])
DOCS = {
    "fold1": {"a": "the supreme court heard civil appeal number 12 of 1990 on 9.10.1987 before shah, j. today.",
              "b": "the appellant and the respondent argued under the indian penal code before the high court."},
    "fold2": {"c": "counsel for the appellant cited 1966 2 scr 286 and the witness spoke on 1.2.1980 at the tribunal.",
              "d": "the state government and the collector filed criminal appeal no. 7 of 2001 in the supreme court."},
}


def tiny_gold(text):
    found = []
    for label, pattern in (("COURT", r"supreme court|high court|tribunal"), ("DATE", r"\d+\.\d+\.\d{4}"),
                           ("APP", r"\bappellant\b"), ("RESP", r"respondent"), ("AUTH", r"state government|collector")):
        found += [[m.start(), m.end(), label, m.group(0)] for m in re.finditer(pattern, text)]
    return found


class TestModelAndScripts(unittest.TestCase):
    def test_padding_does_not_change_a_window_and_gradients_reach_both_parts(self):
        torch.manual_seed(0)
        model = CharacterBoundaryNER(HybridLegalLM.from_config(TINY), 60, len(TAGS)).eval()
        windows = build_windows(["a", "b"], DOCS["fold1"], None, OffsetTokenizer(TOKENIZER), {}, TAG_TO_ID, 16, 8)
        short = min(windows, key=lambda w: len(w["char_ids"]))
        alone = model(**{k: v for k, v in collate_windows([short]).items() if k in MODEL_INPUTS})
        batch = collate_windows([short, max(windows, key=lambda w: len(w["char_ids"]))])
        together = model(**{k: batch[k] for k in MODEL_INPUTS})
        n = len(short["char_ids"])
        self.assertEqual(tuple(together.shape[1:]), (len(batch["char_ids"][0]), len(TAGS)))
        self.assertTrue(torch.allclose(alone[0, :n], together[0, :n], atol=1e-5))
        batch["char_labels"][:, :3] = TAG_TO_ID["B-DATE"]  # give the loss something to push on
        model.train()
        WeightedFocalLoss(torch.ones(len(TAGS)))(model(**{k: batch[k] for k in MODEL_INPUTS}), batch["char_labels"]).backward()
        self.assertIsNotNone(model.backbone.token_embedding.weight.grad)
        self.assertIsNotNone(model.char_head.classifier.weight.grad)

    def test_data_files_and_split(self):
        ids = [str(i) for i in range(70)]
        expected = list(ids)
        random.Random(42).shuffle(expected)
        train, val = split_documents(ids)
        self.assertEqual((val, train), (expected[:7], expected[7:]))
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "Train"))
            with open(os.path.join(tmp, "Train", "fold1-text.json"), "w", encoding="utf-8") as handle:
                json.dump({"x": "the high court"}, handle)
            with open(os.path.join(tmp, "Train", "fold1-gold.json"), "w", encoding="utf-8") as handle:
                json.dump({"x": [[4, 14, "COURT", "high court"], {"start": 0, "end": 3, "label": "AUTH"}]}, handle)
            files = find_data_files(tmp)
            self.assertEqual(read_gold(files["fold1-gold.json"]), {"x": [(4, 14, "COURT"), (0, 3, "AUTH")]})
            texts, gold = load_training_documents([files["fold1-text.json"]], [files["fold1-gold.json"]])
            self.assertEqual(texts["x"][4:14], "high court")
            with open(os.path.join(tmp, "Train", "fold1-gold.json"), "w", encoding="utf-8") as handle:
                json.dump({"x": [[4, 99, "COURT"]]}, handle)
            with self.assertRaises(ValueError):  # offsets past the end of the text
                load_training_documents([files["fold1-text.json"]], [files["fold1-gold.json"]])

    def test_train_infer_evaluate_end_to_end(self):
        train, infer, evaluate = load_script("train"), load_script("infer"), load_script("evaluate")
        with tempfile.TemporaryDirectory() as tmp:
            data = os.path.join(tmp, "data")
            os.makedirs(data)
            for fold, docs in DOCS.items():
                with open(os.path.join(data, f"{fold}-text.json"), "w", encoding="utf-8") as handle:
                    json.dump(docs, handle)
                with open(os.path.join(data, f"{fold}-gold.json"), "w", encoding="utf-8") as handle:
                    json.dump({d: tiny_gold(t) for d, t in docs.items()}, handle)
            with open(os.path.join(data, "fold3-text.json"), "w", encoding="utf-8") as handle:
                json.dump({"t": DOCS["fold1"]["a"]}, handle)
            base = os.path.join(tmp, "tiny_v1.pt")
            torch.manual_seed(0)
            torch.save({"model_state_dict": HybridLegalLM.from_config(TINY).state_dict(), "config": asdict(TINY)}, base)
            out = os.path.join(tmp, "run")
            quiet = contextlib.redirect_stdout(io.StringIO())
            argv = ["train.py", "--data_dir", data, "--base_checkpoint", base, "--output_dir", out, "--epochs", "2",
                    "--window_tokens", "16", "--window_overlap", "8", "--device", "cpu"]
            with mock.patch.object(sys, "argv", argv), quiet:
                train.main()
            saved = torch.load(os.path.join(out, train.CHECKPOINT_NAME), weights_only=True, mmap=True)
            self.assertEqual(set(saved["biases"]), set(LABELS))
            self.assertEqual(saved["window_tokens"], 16)
            with open(os.path.join(out, "prediction.json"), encoding="utf-8") as handle:
                self.assertEqual(list(json.load(handle)), ["t"])

            # infer.py reloads the checkpoint and reproduces train.py's test predictions
            argv = ["infer.py", "--checkpoint", os.path.join(out, train.CHECKPOINT_NAME), "--text_file",
                    os.path.join(data, "fold3-text.json"), "--output_dir", os.path.join(tmp, "infer"), "--device", "cpu"]
            with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                infer.main()
            with open(os.path.join(out, "prediction.json"), encoding="utf-8") as a, \
                    open(os.path.join(tmp, "infer", "prediction.json"), encoding="utf-8") as b:
                self.assertEqual(json.load(a), json.load(b))

            argv = ["evaluate.py", "--ground_truth_file", os.path.join(data, "fold2-gold.json"), "--prediction_file",
                    os.path.join(tmp, "infer", "prediction.json"), "--output_json", os.path.join(tmp, "scores.json")]
            with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                evaluate.main()
            with open(os.path.join(tmp, "scores.json"), encoding="utf-8") as handle:
                self.assertEqual(json.load(handle)["documents"], 2)


if __name__ == "__main__":
    unittest.main()
