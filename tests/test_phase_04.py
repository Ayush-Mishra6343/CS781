"""Fast CPU checks for the Phase 4 pipeline (tokenizer, windows, blend, HLG model)."""

import json
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.common.bpe_tokenizer import load_tokenizer  # noqa: E402
from src.phase_04.data import iter_json_array, load_cases, load_split, select_windows  # noqa: E402
from src.phase_04.ensemble import best_threshold, class_scores, rank_blend  # noqa: E402


class TestTokenizerAndWindows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = load_tokenizer()

    def test_round_trip_and_merges(self):
        text = "The appellant was convicted under Section 302 of the Indian Penal Code."
        ids = self.tok.encode(text)
        self.assertEqual(self.tok.decode(ids).rstrip(), text)
        self.assertLess(len(ids), len(text.encode("utf-8")))  # learned merges shorten the bytes

    def test_short_text_is_one_padded_window(self):
        w = select_windows(self.tok, "Appeal dismissed.")
        self.assertEqual(w.shape, (1, 512))
        self.assertEqual(w[0, 0], self.tok.bos_token_id)
        self.assertEqual(w[0, -1], self.tok.pad_token_id)

    def test_long_text_windows_cover_start_and_end(self):
        text = " ".join(f"word{i}" for i in range(3000))
        ids = self.tok.encode(text, add_bos=True)
        w = select_windows(self.tok, text)
        self.assertEqual(w.shape, (8, 512))
        self.assertEqual(w[0].tolist(), ids[:512])     # first window starts at the beginning
        self.assertEqual(w[-1].tolist(), ids[-512:])   # last window ends at the final token

    def test_a_cache_is_not_reused_for_another_file(self):
        """Two files with one case each: the first file's windows must not answer for the second."""
        text, logged = "Appeal {} is allowed.".format, []
        with tempfile.TemporaryDirectory() as d:
            for name in "ab":
                with open(os.path.join(d, f"{name}.json"), "w", encoding="utf-8") as f:
                    json.dump([{"id": name, "text": text(name), "label": 1}], f)
            read = [load_split("dev", os.path.join(d, f"{name}.json"), True, self.tok, cache_dir=d, log=logged.append)[1][0]
                    for name in "abb"]
        for name, window in zip("abb", read):
            np.testing.assert_array_equal(window, select_windows(self.tok, text(name)), err_msg=name)
        self.assertIn("Loaded", logged[-1])  # the third read did come from the cache

    def test_a_cache_of_the_original_pipeline_still_loads(self):
        """Those .npy files don't say which data file they were made from."""
        saved = np.empty(1, dtype=object)
        saved[0] = np.full((1, 512), 7, dtype=np.int32)
        with tempfile.TemporaryDirectory() as d:
            np.save(os.path.join(d, "dev_windows.npy"), saved, allow_pickle=True)
            path = os.path.join(d, "dev.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump([{"id": "a", "text": "Appeal allowed.", "label": 1}], f)
            _, windows = load_split("dev", path, True, self.tok, cache_dir=d, log=lambda *_: None)
        np.testing.assert_array_equal(windows[0], saved[0])


class TestStreamingReader(unittest.TestCase):
    def test_reads_objects_across_chunk_boundaries_and_dedupes(self):
        rows = [{"id": "a", "text": "x" * 50, "label": 1}, {"id": "b", "text": "y \u00e9", "label": 0},
                {"id": "a", "text": "x" * 50, "label": 1}]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "cases.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(rows, f, indent=1)
            self.assertEqual(list(iter_json_array(path, chunk_chars=7)), rows)
            self.assertEqual(load_cases(path, labelled=True), [{"id": "a", "label": 1}, {"id": "b", "label": 0}])
            self.assertEqual(len(load_cases(path, labelled=True, limit=1)), 1)


class TestBlendAndScores(unittest.TestCase):
    def test_threshold_search_matches_a_plain_loop(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 200)
        p = np.clip(0.3 * y + rng.random(200) * 0.7, 0, 1)
        f1, thr, acc = best_threshold(y, p)
        loop = max((class_scores(y, (p >= t).astype(int))["macro_f1"], -i) for i, t in
                   enumerate(np.arange(0.20, 0.801, 0.005)))
        self.assertAlmostEqual(f1, loop[0], places=12)
        self.assertAlmostEqual(acc, class_scores(y, (p >= thr).astype(int))["accuracy"], places=12)

    def test_rank_blend(self):
        probs = {"a": np.array([0.1, 0.9, 0.5]), "b": np.array([0.3, 0.2, 0.1])}
        blended = rank_blend(probs, {"a": 0.75, "b": 0.25})
        np.testing.assert_allclose(blended, 0.75 * np.array([1, 3, 2]) / 3 + 0.25 * np.array([3, 2, 1]) / 3)


class TestHLGModel(unittest.TestCase):
    def setUp(self):
        from src.phase_01.model import HybridLegalLM
        from src.phase_04.hlg_model import HierarchicalLocalGlobalModel
        torch.manual_seed(0)
        backbone = HybridLegalLM(vocab_size=300, n_embd=64, n_layer=2, n_head=4, n_kv_head=2, max_seq_len=32,
                                 global_layers=[0, 1])
        self.model = HierarchicalLocalGlobalModel(backbone, rank=4, alpha=8.0, dim=64).eval()

    def test_adapters_start_as_identity(self):
        attn = self.model.backbone.blocks[0].attention
        x = torch.randn(2, 16, 64)
        torch.testing.assert_close(attn.q_proj(x), attn.q_proj.base(x))

    def test_forward_on_cases_with_different_window_counts(self):
        cases = [torch.randint(1, 300, (k, 16)) for k in (1, 3)]
        logits = self.model(cases, [c.ne(0) for c in cases])
        self.assertEqual(logits.shape, (2, 2))

    def test_checkpoint_keeps_adapters(self):
        from src.phase_04.hlg_model import trainable_state_dict
        names = trainable_state_dict(self.model).keys()
        self.assertTrue(any(".q_proj.B." in n for n in names))
        self.assertTrue(any(n.startswith("global_transformer.") for n in names))
        self.assertFalse(any(n.endswith(".base.weight") for n in names))  # frozen weights stay out


if __name__ == "__main__":
    unittest.main()
