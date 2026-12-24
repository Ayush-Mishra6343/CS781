"""Fast CPU checks for the Phase 5 pipeline (windows, cache, official scoring, LSI model)."""

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from dataclasses import asdict

import numpy as np
import torch
from sklearn.metrics import f1_score

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from src.common.bpe_tokenizer import load_tokenizer  # noqa: E402
from src.common.trainable_state import load_trainable_state, trainable_state_dict  # noqa: E402
from src.phase_01.model import HybridLegalLM, ModelConfig  # noqa: E402
from src.phase_05.dataset import segment_tokens_into_windows  # noqa: E402
from src.phase_05.models import HLGSwiGLULoRMALSI, V1LegalLM  # noqa: E402
from src.phase_05.windows import load_split, masks_from_lengths  # noqa: E402


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"p5_{name}", os.path.join(REPO_ROOT, "scripts", "phase_05", f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


p5_evaluate, p5_train = load_script("evaluate"), load_script("train")


class TestCompactWindows(unittest.TestCase):
    def test_masks_from_lengths_match_the_original_float_masks(self):
        # Empty, short, exactly one window, and long documents (2 and 4 windows).
        for n_tokens in (0, 5, 512, 700, 3000):
            w_ids, t_mask, w_mask, _ = segment_tokens_into_windows(list(range(1, n_tokens + 1)), 512, 4, 0)
            token_mask, window_mask = masks_from_lengths(t_mask.sum(dim=1).long().unsqueeze(0))
            self.assertTrue(torch.equal(token_mask[0], t_mask), n_tokens)
            self.assertTrue(torch.equal(window_mask[0], w_mask), n_tokens)

    def test_split_cache_round_trip(self):
        rows = [{"id": "c1", "text": "Section 302 applies.", "labels": [3, 3, 99]},
                {"id": "c2", "text": " ".join(["word"] * 900), "labels": [0]},
                {"id": "c3", "text": "", "labels": []}]
        tok = load_tokenizer()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "dev.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(rows, f)
            quiet = lambda *_: None  # noqa: E731
            built = load_split("dev", path, tok, True, cache_dir=d, log=quiet)
            self.assertTrue(os.path.exists(os.path.join(d, "dev_windows.npz")))
            cached = load_split("dev", path, tok, True, cache_dir=d, limit=2, log=quiet)
        self.assertEqual(built["ids"], ["c1", "c2", "c3"])
        self.assertEqual(built["tokens"].shape, (3, 4, 512))
        self.assertEqual(built["targets"][0].nonzero()[0].tolist(), [3, 99])  # duplicate label counted once
        self.assertEqual(built["lengths"][1].tolist()[:2], [512, 512])  # 900+ tokens -> first and last window
        self.assertEqual(cached["ids"], ["c1", "c2"])
        np.testing.assert_array_equal(cached["tokens"], built["tokens"][:2])


    def test_a_cache_is_not_reused_for_another_file(self):
        """infer.py calls every input "input": the dev file's windows must not answer for the test file."""
        tok, quiet = load_tokenizer(), lambda *_: None
        with tempfile.TemporaryDirectory() as d:
            for name in ("dev", "test"):
                with open(os.path.join(d, f"{name}.json"), "w", encoding="utf-8") as f:
                    json.dump([{"id": f"{name}1", "text": f"The {name} case."}], f)
            ids = [load_split("input", os.path.join(d, f"{name}.json"), tok, False, cache_dir=d, log=quiet)["ids"]
                   for name in ("dev", "test", "test")]
        self.assertEqual(ids, [["dev1"], ["test1"], ["test1"]])

    def test_a_labelled_split_without_labels_is_an_error(self):
        """The test file read as a dev file would count every case as having no statutes."""
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "test.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump([{"id": "t1", "text": "A case without labels."}], f)
            with self.assertRaisesRegex(ValueError, "t1 has no labels"):
                load_split("dev", path, load_tokenizer(), True, log=lambda *_: None)


class TestOfficialScoring(unittest.TestCase):
    def test_score_matches_sklearn_and_the_label_count_rule(self):
        rng = np.random.default_rng(0)
        truth = {f"d{i}": sorted(rng.choice(5, size=rng.integers(1, 3), replace=False).tolist()) for i in range(40)}
        preds = [{"id": k, "pred": sorted(rng.choice(5, size=rng.integers(0, 3), replace=False).tolist())}
                 for k in reversed(list(truth))]  # order must not matter
        got = p5_evaluate.score(truth, preds)
        y_true = p5_evaluate.to_matrix(list(truth.values()), 5)
        by_id = {r["id"]: r["pred"] for r in preds}
        y_pred = p5_evaluate.to_matrix([by_id[k] for k in truth], 5)
        self.assertEqual(got["labels"], 5)  # largest gold id + 1
        self.assertAlmostEqual(got["macro_f1"], f1_score(y_true, y_pred, average="macro", zero_division=0))
        self.assertAlmostEqual(got["micro_f1"], f1_score(y_true, y_pred, average="micro", zero_division=0))

    def test_score_rejects_bad_files(self):
        truth = {"a": [0, 1], "b": [1]}
        with self.assertRaises(ValueError):
            p5_evaluate.score(truth, [{"id": "a", "pred": [0]}])  # an id is missing
        with self.assertRaises(ValueError):
            p5_evaluate.score(truth, [{"id": "a", "pred": [2]}, {"id": "b", "pred": []}])  # statute 2 doesn't exist


class TestLSIModel(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        backbone = V1LegalLM(vocab_size=300, n_embd=64, n_layer=2, n_head=4, n_kv_head=2, max_seq_len=32)
        self.plain = V1LegalLM(vocab_size=300, n_embd=64, n_layer=2, n_head=4, n_kv_head=2, max_seq_len=32)
        self.plain.load_state_dict(backbone.state_dict())
        self.model = HLGSwiGLULoRMALSI(backbone, num_labels=100, hidden_dim=64, max_windows=4).eval()
        lengths = torch.tensor([[32, 32, 32, 32], [10, 0, 0, 0]])
        token_mask, window_mask = masks_from_lengths(lengths, window_len=32)
        self.inputs = (torch.randint(1, 300, (2, 4, 32)) * token_mask.long(), token_mask, window_mask)

    def test_adapters_start_as_identity(self):
        ids = self.inputs[0][:, 0]
        with torch.no_grad():
            self.assertTrue(torch.allclose(self.model.backbone.extract_features(ids), self.plain.extract_features(ids)))

    def test_accepts_a_model_from_the_phase_1_script_but_not_a_hybrid_one(self):
        """The hybrid model has the same weight names, so without a check it would load and run as another model."""
        with tempfile.TemporaryDirectory() as d:
            for name, global_layers in (("full.pt", [0, 1]), ("hybrid.pt", [0])):
                cfg = ModelConfig(vocab_size=300, n_embd=64, n_layer=2, n_head=4, n_kv_head=2, max_seq_len=512,
                                  global_layers=global_layers)
                torch.save({"model_state_dict": HybridLegalLM.from_config(cfg).state_dict(), "config": asdict(cfg)},
                           os.path.join(d, name))
            quiet = lambda *_: None  # noqa: E731
            model = p5_train.build_model(os.path.join(d, "full.pt"), torch.device("cpu"), quiet)
            self.assertEqual(len(model.backbone.blocks), 2)
            with self.assertRaises(SystemExit) as stop:
                p5_train.build_model(os.path.join(d, "hybrid.pt"), torch.device("cpu"), quiet)
        self.assertIn("full-attention", str(stop.exception))

    def test_forward_and_checkpoint_round_trip(self):
        with torch.no_grad():
            logits = self.model(*self.inputs)
        self.assertEqual(tuple(logits.shape), (2, 100))
        self.assertTrue(torch.isfinite(logits).all())
        state = trainable_state_dict(self.model)
        self.assertTrue(any(".A_gate." in k for k in state))  # adapter weights are saved
        self.assertEqual(load_trainable_state(self.model, state), [])


if __name__ == "__main__":
    unittest.main()
