"""Fast CPU checks for the Phase 3 pipeline (vectors, tagger, training pieces, vote, scores, scripts).

Several tests compare against small copies of the notebooks' original code, so
a change that alters a result fails.
"""

import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from collections import Counter
from dataclasses import asdict
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from src.common.bpe_tokenizer import load_tokenizer  # noqa: E402
from src.common.metrics import compute_macro_f1  # noqa: E402
from src.phase_01.model import HybridLegalLM, ModelConfig  # noqa: E402
from src.phase_03.context_model import ContextBiLSTM, collate_documents, load_context_checkpoint, predict_documents  # noqa: E402
from src.phase_03.data import load_label_vocab, load_split  # noqa: E402
from src.phase_03.features import encode_sentence, feature_loader, sentence_vectors  # noqa: E402
from src.phase_03.metrics import macro_scores  # noqa: E402
from src.phase_03.training import class_weights, pair_loss, sampled_pairs, shuffled_pairs, train  # noqa: E402
from src.phase_03.vote import vote_documents, vote_sentence  # noqa: E402

ROLES = ["Fact", "Issue", "ArgumentPetitioner", "ArgumentRespondent", "Statute", "Dissent",
         "PrecedentReliedUpon", "PrecedentNotReliedUpon", "PrecedentOverruled", "RulingByLowerCourt",
         "RatioOfTheDecision", "RulingByPresentCourt", "None"]
TINY = ModelConfig(vocab_size=25000, n_embd=32, n_layer=2, n_head=4, n_kv_head=2, max_seq_len=1024,
                   global_layers=[0, 1])


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"p3_{name}", os.path.join(REPO_ROOT, "scripts", "phase_03", f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def notebook_vote(labels):
    """The ensemble notebook's rule, copied."""
    if labels[0] == labels[1] == labels[2]:
        return labels[0]
    counts = Counter(labels)
    top = max(counts.values())
    if top >= 2:
        return next(label for label, count in counts.items() if count == top)
    return labels[0]


def random_docs(rng, n_docs, dim=8, n_labels=13, min_len=3, max_len=9):
    docs = []
    for i in range(n_docs):
        n = int(rng.integers(min_len, max_len + 1))
        features = torch.tensor(rng.normal(size=(n, dim)), dtype=torch.float32)
        # a learnable rule: the role is set by the sign pattern of two features
        labels = [int(2 * (f[0] > 0) + (f[1] > 0)) for f in features]
        docs.append({"id": f"d{i}", "features": features, "labels": labels, "sentences": ["x"] * n})
    return docs


class VoteTests(unittest.TestCase):
    def test_majority_and_ties(self):
        self.assertEqual(vote_sentence(["Fact", "Fact", "Fact"]), "Fact")
        self.assertEqual(vote_sentence(["Fact", "Issue", "Issue"]), "Issue")
        self.assertEqual(vote_sentence(["Fact", "Issue", "None"]), "Fact")  # all differ: the first model's
        self.assertEqual(vote_sentence(["Fact", "Issue"]), "Fact")

    def test_matches_the_notebook_rule(self):
        rng = np.random.default_rng(0)
        for _ in range(2000):
            labels = list(rng.choice(ROLES[:4], size=3))
            self.assertEqual(vote_sentence(labels), notebook_vote(labels))

    def test_documents_keep_order_and_reject_mismatches(self):
        a = {"x": ["Fact", "Issue"], "y": ["None"]}
        b = {"y": ["Fact"], "x": ["Fact", "None"]}
        c = {"x": ["Issue", "None"], "y": ["Fact"]}
        out = vote_documents([a, b, c])
        self.assertEqual(list(out), ["x", "y"])
        self.assertEqual(out, {"x": ["Fact", "None"], "y": ["Fact"]})
        with self.assertRaises(ValueError):
            vote_documents([a, {"x": ["Fact"], "y": ["None"]}])


class ScoreTests(unittest.TestCase):
    def test_f1_matches_the_shared_metric_and_counts_absent_roles(self):
        rng = np.random.default_rng(1)
        gold, pred = rng.integers(0, 9, 500), rng.integers(0, 11, 500)  # roles 11, 12 never occur
        s = macro_scores(gold, pred, 13)
        self.assertAlmostEqual(s["macro_f1"], compute_macro_f1(gold, pred, 13), places=12)
        self.assertEqual(s["per_role_f1"][12], 0.0)

    def test_precision_and_recall_by_hand(self):
        s = macro_scores([0, 0, 1, 1], [0, 1, 1, 1], 2)
        self.assertAlmostEqual(s["macro_precision"], (1.0 + 2 / 3) / 2)
        self.assertAlmostEqual(s["macro_recall"], (0.5 + 1.0) / 2)


class ModelTests(unittest.TestCase):
    def test_size_matches_the_saved_checkpoints(self):
        model = ContextBiLSTM()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 3_684_877)
        out = model(torch.randn(2, 5, 768), torch.tensor([5, 3]))
        self.assertEqual(tuple(out.shape), (2, 5, 13))

    def test_all_checkpoint_formats_load_to_the_same_model(self):
        torch.manual_seed(0)
        model = ContextBiLSTM(input_dim=8, hidden_dim=4).eval()
        state = model.state_dict()
        renamed = {("context." + k[5:] if k.startswith("lstm.") else k): v for k, v in state.items()}
        docs = random_docs(np.random.default_rng(2), 3)
        expected = predict_documents(model, docs, "cpu")
        with tempfile.TemporaryDirectory() as tmp:
            for name, saved in [("first.pt", {"context_state_dict": state}),
                                ("later.pt", {"model_state_dict": renamed}),
                                ("scripts.pt", {"model_state_dict": state})]:
                torch.save(saved, os.path.join(tmp, name))
                loaded, _ = load_context_checkpoint(os.path.join(tmp, name))
                self.assertEqual(predict_documents(loaded, docs, "cpu"), expected)

    def test_batching_does_not_change_predictions(self):
        torch.manual_seed(0)
        model = ContextBiLSTM(input_dim=8, hidden_dim=4).eval()
        docs = random_docs(np.random.default_rng(3), 5)
        self.assertEqual(predict_documents(model, docs, "cpu", batch_size=1),
                         predict_documents(model, docs, "cpu", batch_size=4))


class TrainingTests(unittest.TestCase):
    def test_class_weights_match_the_notebook_formula(self):
        rng = np.random.default_rng(4)
        cl = [{"labels": list(rng.integers(0, 11, 60))} for _ in range(4)]
        it = [{"labels": list(rng.choice([0, 1, 2, 3, 10, 12], 25))} for _ in range(3)]
        # the context notebook: counts scaled to equal-size domains, then (mean/count) ** 0.5, capped at 3
        cl_counts = np.bincount([y for d in cl for y in d["labels"]], minlength=13).astype(float)
        it_counts = np.bincount([y for d in it for y in d["labels"]], minlength=13).astype(float)
        n_cl, n_it = cl_counts.sum(), it_counts.sum()
        counts = (cl_counts / n_cl + it_counts / n_it) * min(n_cl, n_it)
        present = counts > 0
        expected = np.zeros(13, dtype=np.float32)
        expected[present] = np.minimum((counts[present].mean() / counts[present]) ** 0.5, 3.0)
        np.testing.assert_allclose(class_weights({"CL": cl, "IT": it}, 13).numpy(), expected, rtol=1e-6)

    def test_sampled_pairs_draw_like_the_notebook(self):
        cl, it = [{"i": i} for i in range(7)], [{"i": i} for i in range(5)]
        rng = np.random.default_rng(1042)  # the notebook's draw for seed 1042
        cl_index = rng.choice(7, size=5, replace=False)
        it_index = rng.choice(5, size=5, replace=False)
        expected = [(int(cl_index[k]), int(it_index[k])) for k in rng.permutation(5)]
        self.assertEqual([(a["i"], b["i"]) for a, b in sampled_pairs(cl, it, 1042)], expected)
        with self.assertRaises(ValueError):
            list(shuffled_pairs(cl, it, 0))
        self.assertEqual(sorted(a["i"] for a, _ in shuffled_pairs(cl[:5], it, 0)), list(range(5)))

    def test_pair_loss_matches_the_notebooks_masked_form(self):
        torch.manual_seed(0)
        logits = torch.randn(2, 6, 13)
        labels = torch.tensor([[0, 3, 3, 12, -100, -100], [1, 1, 2, 4, 5, 0]])
        lengths = torch.tensor([4, 6])
        weights = torch.rand(13) + 0.1
        per_token = F.cross_entropy(logits.reshape(-1, 13), labels.reshape(-1), weight=weights,
                                    ignore_index=-100, reduction="none").reshape(labels.shape)
        expected = torch.stack([per_token[i][labels[i] != -100].sum() / weights[labels[i][labels[i] != -100]].sum()
                                for i in range(2)]).mean()
        self.assertAlmostEqual(float(pair_loss(logits, labels, lengths, weights)), float(expected), places=5)

    def test_training_learns_and_the_checkpoint_reloads(self):
        rng = np.random.default_rng(5)
        train_docs = {"CL": random_docs(rng, 6), "IT": random_docs(rng, 6)}
        dev_docs = {"CL": random_docs(rng, 3), "IT": random_docs(rng, 3)}
        torch.manual_seed(0)
        model = ContextBiLSTM(input_dim=8, hidden_dim=16, n_labels=13)
        history, best_epoch, metrics = train(
            model, train_docs, class_weights(train_docs, 13), epochs=12, lr=1e-2, weight_decay=1e-3,
            pairs=sampled_pairs, seed=0, device="cpu", n_labels=13, dev_docs=dev_docs, patience=12, log=lambda *_: None)
        self.assertLess(history[-1]["mean_pair_loss"], history[0]["mean_pair_loss"])
        self.assertGreater(metrics["pooled"]["macro_f1"], 0.15)  # 4 of 13 roles occur, so 4/13 is perfect
        self.assertEqual(metrics["mean_domain_macro_f1"], max(h["dev_mean_domain_macro_f1"] for h in history))
        with tempfile.TemporaryDirectory() as tmp:
            torch.save({"model_state_dict": model.state_dict()}, os.path.join(tmp, "m.pt"))
            loaded, _ = load_context_checkpoint(os.path.join(tmp, "m.pt"))
            self.assertEqual(predict_documents(loaded, dev_docs["CL"], "cpu"), predict_documents(model, dev_docs["CL"], "cpu"))

    def test_collate_marks_padding(self):
        docs = random_docs(np.random.default_rng(6), 2, min_len=2, max_len=2) + random_docs(np.random.default_rng(7), 1, min_len=4, max_len=4)
        features, lengths, labels = collate_documents(docs, "cpu")
        self.assertEqual(lengths.tolist(), [2, 2, 4])
        self.assertEqual(labels[0, 2:].tolist(), [-100, -100])


class FeatureTests(unittest.TestCase):
    def test_padding_does_not_change_a_sentence_vector(self):
        torch.manual_seed(0)
        backbone = HybridLegalLM.from_config(TINY).eval()
        tokenizer = load_tokenizer(None)
        sentences = ["The appeal is allowed.", "", "Section 10 of the Act applies to the transfer of shares.", "Held"]
        token_lists = [encode_sentence(tokenizer, s)[0] for s in sentences]
        self.assertEqual(token_lists[1], [tokenizer.unk_token_id])  # an empty sentence becomes <unk>
        batched = sentence_vectors(backbone, token_lists, torch.device("cpu"), tokenizer.pad_token_id, batch_size=4)
        single = sentence_vectors(backbone, token_lists, torch.device("cpu"), tokenizer.pad_token_id, batch_size=1)
        torch.testing.assert_close(batched, single, rtol=1e-5, atol=1e-5)
        self.assertEqual(tuple(batched.shape), (4, 32))

    def test_cached_vectors_are_not_reused_for_another_model(self):
        """Also when the new Phase 1 file has the same name and size, as a retrained one has."""
        docs = {"CL": [{"id": "d", "sentences": ["The appeal is allowed.", "Held"], "labels": None}]}
        vectors = []
        with tempfile.TemporaryDirectory() as tmp:
            base = os.path.join(tmp, "v1.pt")
            for seed in (0, 1):
                torch.manual_seed(seed)
                torch.save({"model_state_dict": HybridLegalLM.from_config(TINY).state_dict(), "config": asdict(TINY)}, base)
                load = feature_loader(base, None, tmp, torch.device("cpu"), log=lambda *_: None)
                vectors.append(load(docs, "test")["CL"][0]["features"].clone())
                del load
        self.assertFalse(torch.allclose(vectors[0], vectors[1]))

    def test_long_sentences_are_cut(self):
        tokenizer = load_tokenizer(None)
        ids, cut = encode_sentence(tokenizer, "word " * 600)
        self.assertTrue(cut)
        self.assertEqual(len(ids), 512)


def write_tiny_data(folder):
    """Two labelled documents per domain and split, one test document per domain."""
    os.makedirs(os.path.join(folder, "Train"))
    os.makedirs(os.path.join(folder, "Test"))
    with open(os.path.join(folder, "Train", "label_vocab.json"), "w", encoding="utf-8") as handle:
        json.dump({role: i for i, role in enumerate(ROLES)}, handle)
    sentences = ["The appellant filed a suit.", "The issue is whether the contract is void.",
                 "Counsel for the appellant argued that it was valid.", "Section 23 of the Contract Act applies.",
                 "We hold that the contract is void.", "The appeal is dismissed."]
    roles = ["Fact", "Issue", "ArgumentPetitioner", "Statute", "RatioOfTheDecision", "RulingByPresentCourt"]
    for domain in ("CL", "IT"):
        for split in ("train", "dev"):
            docs = [{"id": f"{domain}_{split}_{i}", "text": sentences[i:], "labels": roles[i:]} for i in range(2)]
            with open(os.path.join(folder, "Train", f"{domain}_{split}.json"), "w", encoding="utf-8") as handle:
                json.dump(docs, handle)
        with open(os.path.join(folder, "Test", f"{domain}_test.json"), "w", encoding="utf-8") as handle:
            json.dump({f"{domain}_t": sentences[::-1]}, handle)


class DataAndScriptTests(unittest.TestCase):
    def test_files_load_and_mistakes_are_caught(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_tiny_data(tmp)
            vocab = load_label_vocab(tmp)
            train_docs = load_split(tmp, "CL", "train", vocab)
            self.assertEqual(train_docs[1]["labels"], [vocab["Issue"], vocab["ArgumentPetitioner"], vocab["Statute"],
                                                      vocab["RatioOfTheDecision"], vocab["RulingByPresentCourt"]])
            self.assertIsNone(load_split(tmp, "IT", "test", vocab)[0]["labels"])
            with open(os.path.join(tmp, "Train", "IT_dev.json"), "w", encoding="utf-8") as handle:
                json.dump([{"id": "x", "text": ["a", "b"], "labels": ["Fact"]}], handle)
            with self.assertRaises(ValueError):
                load_split(tmp, "IT", "dev", vocab)

    def test_every_model_votes_when_file_names_repeat(self):
        """runs/a/best.pt, runs/b/best.pt and runs/c/best.pt are three votes, not one."""
        infer = load_script("infer")
        with tempfile.TemporaryDirectory() as tmp:
            data, prediction = os.path.join(tmp, "data"), os.path.join(tmp, "prediction.json")
            write_tiny_data(data)
            base = os.path.join(tmp, "tiny_v1.pt")
            torch.manual_seed(0)
            torch.save({"model_state_dict": HybridLegalLM.from_config(TINY).state_dict(), "config": asdict(TINY)}, base)
            taggers = [os.path.join(tmp, run, "best.pt") for run in "abc"]
            for path in taggers:
                os.makedirs(os.path.dirname(path))
                torch.save({"model_state_dict": ContextBiLSTM(input_dim=32, hidden_dim=4).state_dict()}, path)

            def run(checkpoints):
                argv = ["infer.py", "--base_checkpoint", base, "--data_dir", data, "--cache_dir", os.path.join(tmp, "features"),
                        "--device", "cpu", "--output_file", prediction, "--checkpoints", *checkpoints]
                with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                    infer.main()

            run(taggers)
            with open(os.path.join(tmp, "prediction_by_model.json"), encoding="utf-8") as handle:
                self.assertEqual(len(json.load(handle)["predictions"]), 3)
            with self.assertRaises(SystemExit):
                run([taggers[0], taggers[0]])  # the same file twice would count its vote twice

    def test_train_infer_evaluate_end_to_end(self):
        train_script, infer, evaluate = load_script("train"), load_script("infer"), load_script("evaluate")
        with tempfile.TemporaryDirectory() as tmp:
            data, out = os.path.join(tmp, "data"), os.path.join(tmp, "run")
            write_tiny_data(data)
            base = os.path.join(tmp, "tiny_v1.pt")
            torch.manual_seed(0)
            torch.save({"model_state_dict": HybridLegalLM.from_config(TINY).state_dict(), "config": asdict(TINY)}, base)
            common = ["--base_checkpoint", base, "--data_dir", data, "--cache_dir", os.path.join(tmp, "features"),
                      "--device", "cpu"]
            quiet = contextlib.redirect_stdout(io.StringIO())
            with mock.patch.object(sys, "argv", ["train.py", "--recipe", "context", "--epochs", "2",
                                                 "--output_dir", out] + common), quiet:
                train_script.main()
            context = os.path.join(out, "phase3_context.pt")
            # --init_checkpoint only works with "continue"; another recipe would ignore it and overwrite this tagger.
            with mock.patch.object(sys, "argv", ["train.py", "--epochs", "1", "--init_checkpoint", context,
                                                 "--output_dir", out] + common), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit):
                train_script.main()
            with mock.patch.object(sys, "argv", ["train.py", "--recipe", "continue", "--epochs", "1",
                                                 "--init_checkpoint", context, "--output_dir", out] + common), \
                    contextlib.redirect_stdout(io.StringIO()):
                train_script.main()
            saved = torch.load(os.path.join(out, "phase3_continue.pt"), weights_only=True)
            self.assertIn(saved["candidate_accepted"], (True, False))
            with mock.patch.object(sys, "argv", ["train.py", "--recipe", "refit", "--epochs", "1",
                                                 "--output_dir", out] + common), contextlib.redirect_stdout(io.StringIO()):
                train_script.main()
            self.assertIsNone(torch.load(os.path.join(out, "phase3_refit.pt"), weights_only=True)["dev_metrics"])

            prediction = os.path.join(tmp, "dev_prediction.json")
            with mock.patch.object(sys, "argv", ["infer.py", "--split", "dev", "--checkpoints", context,
                                                 os.path.join(out, "phase3_continue.pt"), "--output_file", prediction,
                                                 "--output_zip", os.path.join(tmp, "submission.zip")] + common), \
                    contextlib.redirect_stdout(io.StringIO()):
                infer.main()
            with open(prediction, encoding="utf-8") as handle:
                roles = json.load(handle)
            self.assertEqual(list(roles), ["CL_dev_0", "CL_dev_1", "IT_dev_0", "IT_dev_1"])
            self.assertEqual(len(roles["CL_dev_1"]), 5)

            scores = os.path.join(tmp, "scores.json")
            with mock.patch.object(sys, "argv", ["evaluate.py", "--prediction", prediction, "--data_dir", data,
                                                 "--split", "dev", "--output_json", scores]), \
                    contextlib.redirect_stdout(io.StringIO()):
                evaluate.main()
            with open(scores, encoding="utf-8") as handle:
                self.assertIn("mean_domain_macro_f1", json.load(handle))


if __name__ == "__main__":
    unittest.main()
