"""Checks for the Phase 1 and Phase 7 scripts: checkpoint compatibility and end-to-end runs on toy data."""

import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)

from src.phase_01.model import HybridLegalLM, ModelConfig  # noqa: E402


class TestPhase1Model(unittest.TestCase):
    def test_full_size_matches_notebook_checkpoint_layout(self):
        """Same parameter count and tensor names as the notebook, including feed-forward biases."""
        model = HybridLegalLM()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 94_762_752)
        keys = set(model.state_dict())
        self.assertIn("blocks.0.ffn.fc1.bias", keys)
        self.assertIn("blocks.11.ffn.fc2.bias", keys)
        self.assertEqual(len(keys), 123)

    def test_local_layers_see_exactly_256_tokens(self):
        model = HybridLegalLM(n_layer=2, max_seq_len=512)
        local = model.blocks[1].attention
        self.assertFalse(local.is_global)
        mask = local.build_attention_mask(300, 300, 0, "cpu")
        last = 299
        self.assertTrue(mask[last, last - 255])
        self.assertFalse(mask[last, last - 256])
        self.assertFalse(mask[0, 1])  # causal
        self.assertEqual(int(mask[last].sum()), 256)

    def test_config_from_repo_file_and_v1_checkpoint(self):
        with open(os.path.join(REPO, "configs", "phase_01", "config.json"), encoding="utf-8") as f:
            cfg = ModelConfig.from_dict(json.load(f))
        self.assertEqual((cfg.vocab_size, cfg.n_layer, cfg.global_layers), (25000, 12, [0, 4, 8, 11]))
        v1 = ModelConfig.from_dict({"vocab_size": 25000, "n_layer": 12, "context_length": 1024})
        self.assertEqual(v1.global_layers, list(range(12)))

    def test_forward_with_targets_returns_loss(self):
        model = HybridLegalLM(n_layer=2, max_seq_len=64)
        x = torch.randint(0, 25000, (2, 16))
        logits, _, loss = model(x, targets=x)
        self.assertEqual(logits.shape, (2, 16, 25000))
        self.assertTrue(torch.isfinite(loss))

    def test_kv_cache_matches_full_forward(self):
        torch.manual_seed(0)
        model = HybridLegalLM(n_layer=2, max_seq_len=64).eval()
        x = torch.randint(0, 25000, (1, 20))
        with torch.no_grad():
            full, _ = model(x)
            _, past = model(x[:, :19], use_cache=True)
            step, _ = model(x[:, 19:], past_key_values=past, use_cache=True)
        self.assertLess((full[0, -1] - step[0, -1]).abs().max().item(), 1e-4)


class TestPhase1Scripts(unittest.TestCase):
    """train.py and evaluate.py on a tiny model and random tokens."""

    BLOCK = 32

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        self.config = os.path.join(self.tmp, "config.json")
        with open(self.config, "w", encoding="utf-8") as f:
            json.dump({"vocab_size": 300, "n_embd": 32, "n_layer": 2, "n_head": 4, "n_kv_head": 2,
                       "max_seq_len": self.BLOCK}, f)

    def load(self, name):
        spec = importlib.util.spec_from_file_location(f"p1_{name}", os.path.join(REPO, "scripts", "phase_01", f"{name}.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def write_tokens(self, blocks):
        path = os.path.join(self.tmp, "train_tokens.bin")
        np.random.default_rng(0).integers(0, 300, blocks * self.BLOCK + 1).astype(np.uint32).tofile(path)
        return path

    def train(self, *args):
        """Run train.py; returns what it printed and the path of its checkpoint."""
        out = io.StringIO()
        argv = ["train.py", "--config", self.config, "--data_dir", self.tmp, "--output_dir", self.tmp, "--device", "cpu"]
        with mock.patch.object(sys, "argv", argv + list(args)), contextlib.redirect_stdout(out):
            self.load("train").main()
        return out.getvalue(), os.path.join(self.tmp, "hybrid_legal_lm_step.pt")

    def test_training_on_less_than_one_batch_is_an_error(self):
        self.write_tokens(3)
        with self.assertRaises(SystemExit) as stop:
            self.train("--batch_size", "4")
        self.assertIn("batch", str(stop.exception))
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "hybrid_legal_lm_step.pt")))  # nothing untrained is saved

    def test_training_on_less_than_one_block_is_an_error(self):
        np.arange(20, dtype=np.uint32).tofile(os.path.join(self.tmp, "train_tokens.bin"))
        with self.assertRaises(SystemExit) as stop:
            self.train()
        self.assertIn("block", str(stop.exception))

    def test_training_says_when_the_data_ran_out(self):
        self.write_tokens(6)
        printed, checkpoint = self.train("--batch_size", "2", "--steps", "100")
        self.assertIn("3 of 100 steps", printed)
        self.assertEqual(torch.load(checkpoint, weights_only=True)["step"], 3)

    def test_perplexity_needs_one_full_batch(self):
        tokens = self.write_tokens(6)
        _, checkpoint = self.train("--batch_size", "2")
        perplexity = self.load("evaluate").perplexity
        self.assertEqual(perplexity(checkpoint, tokens, block_size=self.BLOCK, max_blocks=5)["blocks"], 4)
        with self.assertRaises(SystemExit):
            perplexity(checkpoint, tokens, block_size=self.BLOCK, max_blocks=3)

    def test_a_prompt_file_needs_an_output(self):
        """Otherwise infer.py generates every text and then throws them all away."""
        errors = io.StringIO()
        with mock.patch.object(sys, "argv", ["infer.py", "--checkpoint", "none.pt", "--test_file", "prompts.json"]), \
                contextlib.redirect_stderr(errors), self.assertRaises(SystemExit):
            self.load("infer").main()
        self.assertIn("--output_file", errors.getvalue())


TOY_QUERIES = {
    "q1": {"text": ["The accused was convicted of murder under section 302.",
                    "Reliance was placed on AIR 1990 SC 100."],
           "relevant_candidates": ["c2", "c3"]},
}
TOY_CANDIDATES = {
    "q1": {"text": ["The accused was convicted of murder under section 302."]},
    "c1": {"text": ["Murder under section 302 and conviction of the accused were upheld."]},
    "c2": {"text": ["Reported as AIR1990 SC100.", "A dispute about a land lease."]},
    "c3": {"text": ["The accused was convicted of murder; section 302 applied."]},
    "c4": {"text": ["A tax appeal about excise duty."]},
}


class TestPhase7Scripts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.q = os.path.join(self.tmp.name, "dev.json")
        self.c = os.path.join(self.tmp.name, "dev_candidates.json")
        with open(self.q, "w", encoding="utf-8") as f:
            json.dump(TOY_QUERIES, f)
        with open(self.c, "w", encoding="utf-8") as f:
            json.dump(TOY_CANDIDATES, f)

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, *args):
        out = subprocess.run([sys.executable, *args], cwd=REPO, capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(out.returncode, 0, out.stderr)
        return out.stdout

    def _load(self, name):
        spec = importlib.util.spec_from_file_location(f"p7_{name}", os.path.join(REPO, "scripts", "phase_07", f"{name}.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def _write(self, name, data):
        path = os.path.join(self.tmp.name, name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        return path

    def test_citation_step_promotes_shared_citation(self):
        infer = self._load("infer")
        bm25 = infer.rank(TOY_QUERIES, TOY_CANDIDATES, "bm25", top_k=2)["q1"]
        cits = infer.rank(TOY_QUERIES, TOY_CANDIDATES, "citations", top_k=2)["q1"]
        self.assertNotIn("q1", bm25)
        self.assertNotEqual(bm25[0], "c2")
        self.assertEqual(cits[0], "c2")

    def test_infer_then_evaluate_cli(self):
        preds = os.path.join(self.tmp.name, "preds.json")
        out = self._run("scripts/phase_07/infer.py", "--queries", self.q, "--candidates", self.c,
                        "--method", "citations", "--top_k", "2", "--output_file", preds)
        self.assertIn("Micro-F1@2 = 1.0000", out)
        out = self._run("scripts/phase_07/evaluate.py", "--prediction_file", preds, "--qrels_file", self.q, "--k", "2")
        self.assertIn("Micro-F1@2:      1.0000", out)
        self.assertIn("True positives:   2 of 2", out)

    def test_fusion_needs_neural_rankings_for_these_queries(self):
        """Neural files of another split would silently turn fusion into the citations method."""
        infer = self._load("infer")
        other_split = self._write("e1.json", {"another_query": ["c1", "c2"]})
        with self.assertRaisesRegex(ValueError, "q1"):
            infer.rank(TOY_QUERIES, TOY_CANDIDATES, "fusion", (other_split, other_split), top_k=2)
        errors = io.StringIO()
        with mock.patch.object(sys, "argv", ["infer.py", "--queries", self.q, "--candidates", self.c, "--top_k", "2",
                                             "--neural_preds", other_split, other_split,
                                             "--output_file", os.path.join(self.tmp.name, "preds.json")]), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(errors), \
                self.assertRaises(SystemExit):  # the default method would ignore the two files
            infer.main()
        self.assertIn("--method fusion", errors.getvalue())

    def test_scoring_against_a_file_without_answers_is_an_error(self):
        preds = self._write("preds.json", {"q1": ["c1", "c2"]})
        no_answers = self._write("test.json", {"q1": {"text": ["A query without answers."]}})
        with mock.patch.object(sys, "argv", ["evaluate.py", "--prediction_file", preds, "--qrels_file", no_answers]), \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as stop:
            self._load("evaluate").main()
        self.assertIn("no answers", str(stop.exception))

    def test_indexing_without_the_candidate_file_is_an_error(self):
        out = subprocess.run([sys.executable, os.path.join(REPO, "scripts", "phase_07", "train.py"), "--data_dir", self.tmp.name],
                             cwd=self.tmp.name, capture_output=True, text=True, encoding="utf-8")
        self.assertNotEqual(out.returncode, 0, out.stdout)
        self.assertIn("test_candidates.json", out.stderr)


if __name__ == "__main__":
    unittest.main()
