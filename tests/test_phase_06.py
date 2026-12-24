"""Phase 6 tests: decoding rules, clean-up, evidence, packing, adapters and a tiny end-to-end run.

The real-data checks (the full pipeline against the submitted outputs) need the course
data and the Phase 1 checkpoints, which are not in the repository; see
submissions/phase_06/README.md for what they showed.
"""

import contextlib
import importlib.util
import io
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
import zipfile
from dataclasses import asdict
from unittest import mock

import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)
from src.phase_01.model import HybridLegalLM, ModelConfig  # noqa: E402
from src.phase_06.cleaning import MANUAL_EDITS, apply_manual_edits, clean_headnote, defects  # noqa: E402
from src.phase_06.data import split_train_val  # noqa: E402
from src.phase_06.evidence import extract_disposition, format_evidence  # noqa: E402
from src.phase_06.generation import apply_penalties, trim_to_last_sentence, v1_generate, v2_generate  # noqa: E402
from src.phase_06.lora import adapter_state_dict, add_lora_to_v2, load_adapters  # noqa: E402
from src.phase_06.packing import SEPARATOR, pack_lead_tail  # noqa: E402
from src.phase_06.prompt import build_prompt  # noqa: E402
from src.phase_06.tokenizer import load_phase1_tokenizer  # noqa: E402
from src.phase_06.v2_model import V2LegalLM  # noqa: E402

TINY_V1 = ModelConfig(vocab_size=25000, n_embd=32, n_layer=2, n_head=4, n_kv_head=2, max_seq_len=1024,
                      global_layers=[0, 1])
TINY_V2 = dict(vocab_size=25000, n_embd=32, n_encoder_layers=4, n_decoder_layers=5, n_head=4,
               source_length=512, target_length=512, ffn_multiplier=4, dropout=0.0)
ARCHIVE = os.path.join(REPO_ROOT, "submissions", "phase_06", "best_official", "prediction.json")
TOKENIZER = load_phase1_tokenizer()


def reference_penalties(logits, generated, rp, n):
    """The submitted run's token-by-token loop, kept here to check the vectorised version."""
    if rp > 1.0 and generated:
        for tok in set(generated):
            logits[tok] = logits[tok] / rp if logits[tok] > 0 else logits[tok] * rp
    if n > 0 and len(generated) >= n:
        prefix = tuple(generated[-(n - 1):])
        for i in range(len(generated) - n + 1):
            if tuple(generated[i:i + n - 1]) == prefix:
                logits[generated[i + n - 1]] = float("-inf")
    return logits


class Stub:
    """A tokenizer stand-in for the decoding tests: ids in, ids out."""
    bos_token_id, eos_token_id = 1, 2

    def decode(self, ids):
        return " ".join(map(str, ids))


class TestDecoding(unittest.TestCase):
    def test_vectorised_penalties_match_the_loop(self):
        rng = random.Random(0)
        for _ in range(300):
            logits = torch.randn(40)
            generated = [rng.randrange(40) for _ in range(rng.randrange(0, 30))]
            rp, n = rng.choice([1.0, 1.12, 1.15]), rng.choice([0, 2, 3])
            got = apply_penalties(logits.clone(), generated, rp, n)
            self.assertTrue(torch.equal(got, reference_penalties(logits.clone(), generated, rp, n)))

    def test_v1_cache_matches_full_recompute(self):
        torch.manual_seed(0)
        model = HybridLegalLM.from_config(TINY_V1).eval()
        prompt = [5, 9, 13, 17, 21]
        fast = v1_generate(model, prompt, Stub(), max_new_tokens=12)
        tokens, out = list(prompt), []
        with torch.no_grad():
            for _ in range(12):  # no cache: rerun the whole sequence every step
                logits = reference_penalties(model(torch.tensor([tokens]))[0][0, -1].clone(), out, 1.12, 3)
                t = int(torch.argmax(logits))
                if t == Stub.eos_token_id:
                    break
                out.append(t)
                tokens.append(t)
        self.assertEqual(fast, " ".join(map(str, out)))

    def test_v2_cache_matches_full_recompute(self):
        torch.manual_seed(0)
        model = V2LegalLM(**TINY_V2).eval()
        source = [1, 40, 41, 42, 43, 44]
        fast = v2_generate(model, source, Stub(), max_new_tokens=10)
        out = []
        with torch.no_grad():
            encoded = model.encode(torch.tensor([source]))
            for _ in range(10):
                logits, _ = model.decode(torch.tensor([[Stub.bos_token_id] + out]), encoded)
                t = int(torch.argmax(reference_penalties(logits[0, -1].clone(), out, 1.15, 3)))
                if t == Stub.eos_token_id:
                    break
                out.append(t)
        self.assertEqual(fast, " ".join(map(str, out)))

    def test_trim_to_last_sentence(self):
        self.assertEqual(trim_to_last_sentence("One sentence here. And a second one that is cut"),
                         "One sentence here. And a second one that is cut")  # trimming would keep < 82%
        self.assertEqual(trim_to_last_sentence("A long first sentence goes on and on here. Cut"),
                         "A long first sentence goes on and on here.")


class TestCleaning(unittest.TestCase):
    def test_dangling_endings(self):
        self.assertEqual(clean_headnote("The appeal was allowed. HELD:"), "The appeal was allowed.")
        self.assertEqual(clean_headnote("The appeal was allowed. 2."), "The appeal was allowed.")
        self.assertEqual(clean_headnote("The appeal was allowed and costs awarded,"), "The appeal was allowed and costs awarded.")
        self.assertEqual(clean_headnote("Reliance was placed on [1960] 1 S.C.R. 5 and [1961"), "Reliance was placed on [1960] 1 S.C.R.")
        closed = clean_headnote("It was held in [State v. Rao and others decided by the High Court")
        self.assertTrue(closed.endswith("High Court]."), closed)

    def test_defects(self):
        self.assertEqual(defects("word " * 60 + "end."), [])
        self.assertIn("fewer than 50 words", defects("Too short."))
        self.assertIn("open square bracket", defects("word " * 60 + "[open."))

    def test_archive_contains_the_hand_edits(self):
        with open(ARCHIVE, encoding="utf-8") as f:
            archive = json.load(f)
        for rec_id, old, new in MANUAL_EDITS:
            self.assertIn(new, archive[rec_id])
            if old not in new:
                self.assertNotIn(old, archive[rec_id])

    def test_apply_manual_edits(self):
        predictions = {rec_id: f"Text {old} more" for rec_id, old, _ in MANUAL_EDITS[:2]}
        self.assertEqual(apply_manual_edits(predictions), ["232", "5994"])
        self.assertIn(MANUAL_EDITS[0][2], predictions["5994"])


class TestEvidence(unittest.TestCase):
    def test_format(self):
        draft = ("The appellant was convicted by the trial court. HELD: 1. The conviction under section 302 cannot "
                 "stand on this evidence alone. 2. The appeal is allowed and the conviction set aside by this Court.")
        block = format_evidence(draft, "judgment text")
        self.assertTrue(block.startswith("DISPOSITION:\nAppeal allowed; impugned judgment set aside.\n\nLEGAL ISSUES:"))
        self.assertIn("PRINCIPAL HOLDINGS:\nThe conviction under section 302 cannot stand on this evidence alone.", block)
        self.assertIn("RATIO DECIDENDI:\nThe appeal is allowed", block)
        self.assertIn("COURT REASONING:\nCourt interpreted applicable statutory scope based on legislative intent.", block)
        self.assertIn("STATUTES AND CITATIONS:\nsection 302", block)
        self.assertIn("ESSENTIAL FACTS:\nThe appellant was convicted by the trial court.", block)
        self.assertEqual(block.count("\n\n"), 8)  # nine headings

    def test_disposition(self):
        self.assertEqual(extract_disposition("the appeal is dismissed"), "Appeal dismissed; impugned order confirmed.")
        self.assertEqual(extract_disposition("matter remanded"), "Matter remanded to lower court for fresh disposal.")
        self.assertEqual(extract_disposition("nothing said"), "Appeal disposed of with directions.")


class TestPackingAndPrompt(unittest.TestCase):
    LONG = " ".join(f"Sentence number {i} describes the facts of the case in some detail." for i in range(300))

    def test_short_text_is_unchanged(self):
        self.assertEqual(pack_lead_tail("A short judgment. It fits.", TOKENIZER, max_tokens=500), "A short judgment. It fits.")

    def test_long_text_keeps_start_and_end(self):
        packed = pack_lead_tail(self.LONG, TOKENIZER, max_tokens=500, lead_ratio=0.67)
        lead, tail = packed.split(SEPARATOR)
        self.assertTrue(lead.startswith("Sentence number 0 "))
        self.assertTrue(tail.endswith("Sentence number 299 describes the facts of the case in some detail."))
        # The budget counts each kept sentence's tokens: two thirds for the opening, the rest for the ending.
        available = 500 - len(TOKENIZER.encode(SEPARATOR))
        count = lambda part: sum(len(TOKENIZER.encode(s + ".")) for s in part.rstrip(".").split(". "))  # noqa: E731
        self.assertLessEqual(count(lead), int(available * 0.67))
        self.assertLessEqual(count(tail), available - int(available * 0.67))

    def test_prompt_budget(self):
        prompt = build_prompt(self.LONG, "DISPOSITION:\n" + self.LONG, TOKENIZER, max_prompt_tokens=720)
        self.assertLessEqual(len(TOKENIZER.encode(prompt)), 730)  # cut pieces are re-encoded, so allow a little drift
        self.assertTrue(prompt.endswith("\n\nFINAL HEADNOTE:\n"))
        evidence = prompt.split("STRUCTURED LEGAL EVIDENCE:\n")[1].split("\n\nFINAL HEADNOTE")[0]
        self.assertLessEqual(len(TOKENIZER.encode(evidence)), 185)


class TestAdapters(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = V2LegalLM(**TINY_V2).eval()
        self.src, self.dec = torch.tensor([[1, 50, 51, 52]]), torch.tensor([[1, 60, 61]])

    def test_new_adapters_change_nothing(self):
        before = self.model(self.src, self.dec)[0]
        trainable = add_lora_to_v2(self.model, rank=4, alpha=8.0, dropout=0.0)
        self.assertTrue(torch.allclose(before, self.model(self.src, self.dec)[0]))
        self.assertEqual(len(adapter_state_dict(self.model)), 74 * 2 + 4)
        self.assertEqual(trainable, sum(v.numel() for v in adapter_state_dict(self.model).values()))

    def test_empty_or_mismatched_adapters_are_refused(self):
        add_lora_to_v2(self.model, rank=4, alpha=8.0)
        with self.assertRaises(ValueError):
            load_adapters(self.model, {})
        renamed = {k.replace(".A.", ".lora_A."): v for k, v in adapter_state_dict(self.model).items()}
        with self.assertRaises(ValueError):
            load_adapters(self.model, renamed)

    def test_round_trip(self):
        add_lora_to_v2(self.model, rank=4, alpha=8.0, dropout=0.0)
        for name, p in self.model.named_parameters():
            if name.endswith(".B.weight"):
                torch.nn.init.normal_(p, std=0.1)
        state, expected = adapter_state_dict(self.model), self.model(self.src, self.dec)[0]
        torch.manual_seed(0)
        fresh = V2LegalLM(**TINY_V2).eval()  # same seed, so the same frozen weights
        add_lora_to_v2(fresh, rank=4, alpha=8.0, dropout=0.0)
        self.assertEqual(load_adapters(fresh, state), 152)
        self.assertTrue(torch.allclose(expected, fresh(self.src, self.dec)[0], atol=1e-6))


class TestData(unittest.TestCase):
    def test_split(self):
        records = [{"id": str(i), "document": f"doc {i % 40}", "summary": "s" if i != 3 else " "} for i in range(100)]
        train, val = split_train_val(records)
        self.assertEqual((len(train) + len(val)), 99)  # the blank summary is dropped
        self.assertFalse({r["document"] for r in train} & {r["document"] for r in val})  # no judgment on both sides
        self.assertEqual([r["id"] for r in val], [r["id"] for r in split_train_val(records)[1]])  # deterministic


class TestWrongInputs(unittest.TestCase):
    """A wrong or incomplete file stops the script with a message that says what is wrong."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        self.test_file = self.write("test.json", [{"id": str(i), "document": f"Judgment {i}."} for i in range(3)])

    def write(self, name, data):
        path = os.path.join(self.tmp, name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        return path

    def message(self, name, *args):
        """Run a script's main() in this process and return the message it stops with."""
        spec = importlib.util.spec_from_file_location(f"p6_{name}", os.path.join(REPO_ROOT, "scripts", "phase_06", f"{name}.py"))
        script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)
        with mock.patch.object(sys, "argv", [f"{name}.py", "--data_file", self.test_file, *args]), \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as stop:
            script.main()
        return str(stop.exception)

    def test_missing_headnotes_are_reported(self):
        incomplete = self.write("prediction.json", {"0": "The appeal was dismissed."})
        self.assertIn("2 judgments have no headnote", self.message("evaluate", "--prediction", incomplete))

    def test_a_missing_raw_file_is_named(self):
        out = os.path.join(self.tmp, "out.json")
        message = self.message("infer", "--raw_file", os.path.join(self.tmp, "gone.json"), "--output_file", out)
        self.assertIn("gone.json", message)

    def test_the_validation_split_needs_summaries(self):
        message = self.message("infer", "--split", "val", "--output_file", os.path.join(self.tmp, "out.json"))
        self.assertIn("summaries", message)

    def test_a_mistyped_tokenizer_path_is_an_error(self):
        """The default vocabulary must not be used without a word."""
        with self.assertRaises(FileNotFoundError):
            load_phase1_tokenizer(os.path.join(self.tmp, "gone.json"))


class TestEndToEnd(unittest.TestCase):
    def test_too_few_judgments_for_one_update_is_an_error(self):
        """Otherwise train.py would save adapters that were never trained."""
        records = [{"id": str(i), "document": f"Judgment {i}. The appeal is allowed.", "summary": "Appeal allowed."}
                   for i in range(12)]
        with tempfile.TemporaryDirectory() as tmp:
            data, model = os.path.join(tmp, "train.json"), os.path.join(tmp, "v2.pt")
            with open(data, "w", encoding="utf-8") as f:
                json.dump(records, f)
            torch.save({"model_state_dict": V2LegalLM(**TINY_V2).state_dict(), "config": TINY_V2}, model)
            r = subprocess.run([sys.executable, os.path.join(REPO_ROOT, "scripts", "phase_06", "train.py"), "--v2_checkpoint",
                                model, "--data_file", data, "--output_dir", tmp, "--limit", "4", "--epochs", "4",
                                "--eval_records", "1", "--amp", "none", "--device", "cpu"],
                               capture_output=True, text=True, cwd=tmp, env={**os.environ, "PYTHONUTF8": "1"})
            self.assertNotEqual(r.returncode, 0, r.stdout[-2000:])
            self.assertIn("--grad_accum", r.stderr)
            self.assertFalse(os.path.exists(os.path.join(tmp, "phase6_v2_evidence_lora.pt")))

    def test_train_infer_evaluate(self):
        words = "court appeal held section order facts petitioner respondent judgment statute".split()
        rng = random.Random(1)
        text = lambda n: " ".join(rng.choice(words) for _ in range(n)).capitalize() + "."  # noqa: E731
        train = [{"id": str(i), "document": " ".join(text(12) for _ in range(6)), "summary": text(20)} for i in range(24)]
        test = [{"id": str(100 + i), "document": " ".join(text(12) for _ in range(6))} for i in range(2)]
        with tempfile.TemporaryDirectory() as tmp:
            path = lambda name: os.path.join(tmp, name)  # noqa: E731
            for name, rows in (("train.json", train), ("test.json", test)):
                with open(path(name), "w", encoding="utf-8") as f:
                    json.dump(rows, f)
            torch.manual_seed(0)
            torch.save({"model_state_dict": V2LegalLM(**TINY_V2).state_dict(), "config": TINY_V2}, path("v2.pt"))
            torch.save({"model_state_dict": HybridLegalLM.from_config(TINY_V1).state_dict(), "config": asdict(TINY_V1)},
                       path("v1.pt"))
            run = lambda script, *a: subprocess.run(  # noqa: E731
                [sys.executable, os.path.join(REPO_ROOT, "scripts", "phase_06", script), *a],
                capture_output=True, text=True, cwd=tmp, env={**os.environ, "PYTHONUTF8": "1"})
            r = run("train.py", "--v2_checkpoint", path("v2.pt"), "--data_file", path("train.json"), "--output_dir", tmp,
                    "--micro_batch", "2", "--grad_accum", "2", "--max_steps", "3", "--warmup_steps", "1",
                    "--eval_records", "2", "--amp", "none", "--device", "cpu")
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            adapters = path("phase6_v2_evidence_lora.pt")
            self.assertEqual(len(torch.load(adapters, weights_only=True)["adapter_state_dict"]), 152)
            common = ["--v1_checkpoint", path("v1.pt"), "--v2_checkpoint", path("v2.pt"), "--adapters", adapters,
                      "--device", "cpu"]
            r = run("infer.py", "--data_file", path("train.json"), "--split", "val", "--output_file", path("val.json"), *common)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            r = run("evaluate.py", "--prediction", path("val.json"), "--data_file", path("train.json"), "--no_bertscore",
                    "--output_json", path("scores.json"))
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            with open(path("scores.json")) as f:
                self.assertIn("rougeL", json.load(f))
            r = run("infer.py", "--data_file", path("test.json"), "--output_file", path("pred.json"),
                    "--output_zip", path("sub.zip"), *common)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            with zipfile.ZipFile(path("sub.zip")) as z:
                self.assertEqual(set(json.loads(z.read("prediction.json"))), {"100", "101"})


if __name__ == "__main__":
    unittest.main()
