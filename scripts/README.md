# Scripts

One folder per phase, each with `train.py`, `infer.py` and `evaluate.py`. Run them from the repository root: `--help` lists the options, and the top of each file explains what it does, with a short example. The models and shared code they use are in [`src/`](../src/).

| Phase | Task | `train.py` | `infer.py` | `evaluate.py` | Checked against the original run |
|:---:|---|---|---|---|---|
| 1 | Language model | Pre-trains the 94.8M-parameter model on a token file | Continues a judgment's text | Held-out perplexity | Perplexity re-measured: 21.23 (hybrid), 21.59 (full attention) |
| 2 | Named entities | Fine-tunes V1 with a per-character tagger, tunes one score offset per label on validation, then tags the test judgments | Tags judgments with exact character spans | Strict span macro-F1 | Runs end to end on synthetic data; the course data and the trained weights were not available for this check |
| 3 | Rhetorical roles | Trains a tagger on frozen V1 sentence vectors (`--recipe context`, `continue` or `refit`) | Runs the taggers and takes a majority vote | Macro-F1 over the 13 roles | The checkpoints give 2,192 of the 2,197 archived test roles, and voting their saved outputs gives the archived file exactly. Each recipe trains in under 2 minutes |
| 4 | Judgment prediction | Trains the HLG SwiGLU-LoRMA model on frozen V1 | `model`: score cases with one checkpoint; `blend`: rank-average four models | Macro-F1 | `blend` rebuilds the archived test predictions exactly (1,517 of 1,517) |
| 5 | Statute identification | Trains the adapters, pooler, cross-window Transformer and statute head on frozen V1 | Lists the statutes whose probability passes the threshold chosen on dev | The course's macro-F1 | Scores the original run's dev probabilities to the same 0.221151 |
| 6 | Summarization | Trains the LoRA adapters of the V2 evidence writer | V2 writes an evidence block, V1 writes the headnote, then clean-up | BERTScore F1 and ROUGE | Regenerates the archived headnotes byte for byte (100 of 100); 0.8223 BERTScore F1 on 100 validation judgments |
| 7 | Prior case retrieval | Builds the BM25 index and prints its statistics (BM25 has nothing to train) | BM25, then the citation bonus, then the neural rank bonus | Micro-F1@7 | `--method fusion` rebuilds the archived predictions exactly (237 of 237) |

**What they need.** The course data from Hugging Face ([`Exploration-Lab/CS-781-Capstone`](https://huggingface.co/datasets/Exploration-Lab/CS-781-Capstone)) and, except for the Phase 7 BM25 and citation steps, the trained weights listed in [`checkpoints/README.md`](../checkpoints/README.md). Phase 1's `train.py` also needs `train_tokens.bin`, and its `evaluate.py` needs `val_tokens.bin` (the corpus as uint32 token ids); section 6 of the Phase 1 pretraining notebook writes both. Phase 7's `--method fusion` and Phase 4's `blend` read saved model outputs that are not published. A GPU is recommended for Phases 2 to 6; the tests run on CPU.

**Tests.** `python -m unittest discover tests/` runs 107 tests, among them checks of the faster code against the original loops and small end-to-end runs of the Phase 3 and Phase 6 pipelines.

Some modules in `src/` are not used by any script (earlier drafts and shared helpers from before these scripts); each says so in its first lines.

Commands for the headline numbers are in [Run it](../README.md#run-it).
