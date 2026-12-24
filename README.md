# Teaching a computer to read Indian court judgments

**CS781 capstone, IIT Kanpur · Ayush Mishra · [report as submitted (PDF)](report/FINAL_REPORT.pdf)** ([some of its scores and model names were corrected later](docs/reproducibility/03_DISCREPANCY_REGISTER.md))

I trained a 95-million-parameter language model on Indian court judgments, built from scratch, then built six legal reading systems on it: from tagging the parties in a judgment to finding the earlier cases it relies on. Every phase has scripts to predict and evaluate, and Phases 1 to 6 also to train. With my saved weights and model outputs, which are not in the repo, the scripts rebuild the archived predictions of four phases.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/overview-dark.svg">
  <img src="docs/figures/overview.svg" width="100%" alt="System overview: an Indian court judgment goes into four language models trained from scratch in Phase 1 (V1 decoder with full attention, 94.8M parameters; V2 encoder-decoder; V3 prefix language model; V4 decoder with hybrid attention). Seven tasks build on them: 1 language modelling (V1 to V4), 2 named entities (V1 fine-tuned), 3 rhetorical roles (V1, vote of 3), 4 judgment prediction (V1, V2, V4, blend of 4), 5 statute identification (V1 plus adapters), 6 summarization (V2 drafts, V1 writes), 7 prior case retrieval (BM25, citations and two neural retrievers, fine-tuned from V1 and V4).">
</picture>

## Key results

| | Result | Evidence |
|---|---|---|
| 1 | **A legal language model trained from scratch.** 94.8M parameters, a 25,000-token vocabulary built for legal text, trained on 100M tokens. Its hybrid attention lets 8 of 12 layers look back only 256 tokens, yet it reaches **perplexity 21.23** on 5M held-out tokens, slightly better than the same model with full attention (21.59). | Re-measured with [`scripts/phase_01/evaluate.py`](scripts/phase_01/evaluate.py); training curves below |
| 2 | **Case citations beat neural search for finding precedents.** A bonus for each citation a judgment shares with a candidate lifts keyword search from **0.3613 to 0.4036** Micro-F1@7 on the dev set. The two neural retrievers add only 0.009 on top, and score about 0.21 on their own. | [`scripts/phase_07/infer.py`](scripts/phase_07/infer.py) on the course dev split; chart below |
| 3 | **The archived predictions can be rebuilt.** With my saved weights and model outputs (not published), the scripts regenerate the archived Phase 6 headnotes **byte for byte (100 of 100, six hand-edited ones included)**, and the Phase 7 rankings query for query (237 of 237). The Phase 4 blend rebuilds its 1,517 test predictions exactly, and the Phase 3 vote its test file (all of it from the taggers' saved outputs, 2,192 of 2,197 roles from their checkpoints). | Each phase's `infer.py` compared with `submissions/phase_0X/best_official/prediction.json`; 107 tests |

## How it works

Each phase of the course was one task on the same kind of document, scored on a hidden test set on Codabench. The course allowed no outside pretrained models, so Phase 1 trained four language models from scratch and every later phase builds on them (diagram above).

**The language model (Phase 1)** is a decoder-only transformer written from scratch in [`src/phase_01/model.py`](src/phase_01/model.py). V1 lets every layer attend to the whole context; the hybrid V4 limits 8 of its 12 layers to the last 256 tokens:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/phase1_architecture-dark.svg">
  <img src="docs/figures/phase1_architecture.svg" width="100%" alt="Phase 1 hybrid model: text is split into 25,000 byte-level BPE tokens, embedded in 768 dimensions and passed through 12 transformer layers, then to next-token probabilities through an output layer tied to the embeddings. Layers 1, 5, 9 and 12 are global (each token attends to every earlier token); the other 8 are local (each token attends only to the last 256 tokens, itself included). Every layer uses rotary position embeddings, grouped-query attention with 12 query heads sharing 4 key/value heads, and RMSNorm.">
</picture>

**Prior case retrieval (Phase 7)** ranks every candidate judgment in the pool for each query judgment:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/phase7_pipeline-dark.svg">
  <img src="docs/figures/phase7_pipeline.svg" width="100%" alt="Phase 7 pipeline. Step 1: BM25 over words and word pairs from the first and last 2,000 words keeps the top 150 candidates, 0.3613 Micro-F1@7 on dev. Step 2: plus 400 for each case citation the query shares with the candidate's first 25 sentences, 0.4036 (+0.0423). Step 3: a bonus when either of two neural retrievers ranks the candidate in its top 10, and more in its top 5, 0.4125 (+0.0089). Result: the top 7 cases; 0.3739 on the hidden test set; best possible with 7 picks on dev 0.6181.">
</picture>

**Summarization (Phase 6)** uses two of the Phase 1 models. V2, with LoRA adapters, reads the judgment and writes a draft. Simple text rules file it under headings such as the outcome, holdings and citations; three of the nine headings (legal issues, procedural history and limitations) hold the same sentence for every judgment. V1 then continues a prompt holding the start and end of the judgment plus that block, and what it writes after `FINAL HEADNOTE:` is the summary ([`scripts/phase_06/infer.py`](scripts/phase_06/infer.py)).

## Worked example

**Retrieval, dev query 0001496509** (*Delhi Judicial Service Association v. State of Gujarat*, 1991; 22 relevant earlier cases). ✓ marks a correct pick, by rank:

| Ranks 1 to 7 | Correct |
|---|---|
| BM25 only: ✗ ✓ ✗ ✓ ✗ ✗ ✓ | 3 of 7 |
| + shared citations: ✓ ✓ ✓ ✓ ✓ ✓ ✓ | 7 of 7 |

The judgment cites earlier cases by reporter (for example *AIR*, *SCC*, *SCR* references). Candidates whose header carries one of those references move to the top, even when their wording differs. Over all 118 dev queries this step finds more correct cases for 23, fewer for 3 and the same number for 92.

**Language model, one continuation** (sampling as in the notebook: temperature 0.7, top-k 50, top-p 0.95; seed 42, CPU):

> **Prompt:** The appellant was convicted under Section 302 of the Indian Penal Code and
>
> **Model:** sentenced to suffer rigorous imprisonment for life. The appellant was acquitted by the High Court of Punjab. The High Court affirmed the conviction and sentence but reduced it to five years rigorous imprisonment. The only question in this appeal is

The style is convincingly legal, but the facts contradict each other (acquitted, then the conviction is affirmed). A small model learns the form of a judgment well before it learns to stay consistent.

## Results, including what did not work

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/phase7_retrieval_ablation-dark.png">
  <img src="docs/figures/phase7_retrieval_ablation.png" width="100%" alt="Bar chart of prior case retrieval scores on 118 dev queries: BM25 0.3613, plus shared citations 0.4036, plus two neural retrievers 0.4125; the neural retrievers alone score 0.2223 and 0.1957; best possible 0.6181">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/phase1_training_curves-dark.png">
  <img src="docs/figures/phase1_training_curves.png" width="100%" alt="Training loss of the hybrid-attention and full-attention language models over 3,000 steps; the curves overlap; validation perplexity 21.23 for hybrid and 21.59 for full attention">
</picture>

| Experiment | Outcome |
|---|---|
| Hybrid vs full attention (Phase 1) | Same quality with 8 of 12 layers limited to the last 256 tokens: perplexity 21.23 vs 21.59. |
| Encoder-decoder and prefix-LM variants (Phase 1) | Worse held-out loss: perplexity 42.3 and 35.8 (values stored in their checkpoints; trained at 512 tokens, so not directly comparable). |
| Neural retrievers on their own (Phase 7) | 0.2223 and 0.1957 dev Micro-F1@7, well below plain BM25 (0.3613). |
| Retrieval ceiling (Phase 7) | Every query must return 7 cases, but 70 of the 118 dev queries have fewer than 7 relevant ones and 39 have more, so even perfect picks score 0.6181 on dev. The submitted system reaches two-thirds of that. |
| Fine-tuning V1 to write summaries (Phase 6) | Never took effect: a naming bug saved an empty file, so the archived headnotes come from V1 as pre-trained, prompted with V2's evidence. The 0.8367 validation score recorded for that fine-tune built its evidence from the reference summaries. Scored without them, the archived pipeline gets 0.8223 BERTScore F1 on 100 validation judgments. [Details](submissions/phase_06/README.md) |
| Blending four models (Phase 4) | Dev macro-F1 0.7008 for the blend vs 0.6956 for the best single model, with the blend's weights chosen on dev; its recorded test score is 0.6886. |
| The best Phase 5 score | The recorded 0.3700 came from an ensemble whose members and combining script were not kept, so it can't be rebuilt. The single model this repo can train scored 0.2212 dev macro-F1 in its original run; its saved dev probabilities give the same number. |

**Official test scores.** These are the scores recorded in [`results/official_submissions.csv`](results/official_submissions.csv). I am re-checking each one against the Codabench leaderboard; until a screenshot is added, treat them as unverified.

| Phase | Task | Submission | Score | Metric | What the repo holds |
|:---:|---|:---:|:---:|---|---|
| 1 | Language modelling | 959798 | 0.8308 | BERTScore F1 | The archived file is the prefix-LM (V3) predictions |
| 2 | Named entities | 974876 | 0.3223 | Strict macro-F1 | The archived file comes from the character-level tagger |
| 3 | Rhetorical roles | 992721 | 0.4337 | Macro-F1 | Model not identified; the archived file is the three-tagger vote, most likely 0.4292 |
| 4 | Judgment prediction | 1009439 | 0.6886 | Macro-F1 | The four-model blend, rebuilt exactly |
| 5 | Statute identification | 1016342 | 0.3700 | Macro-F1 | An ensemble that can't be rebuilt (see above) |
| 6 | Summarization | 1029981 | 0.8363 | BERTScore F1 | The archived file was written after this upload; the best identified upload is 1026947 (0.8362) |
| 7 | Prior case retrieval | 1039640 | 0.3739 | Micro-F1@7 | Rebuilt exactly |

Earlier versions of these records, and the submitted report, credited some runs to outside pretrained models (Legal-RoBERTa, InLegalBERT) and gave some wrong metrics. No notebook or saved output supports those claims (the only trace is an unused code sketch), and the course allowed only the Phase 1 models; the corrections and their evidence are in [`docs/reproducibility/03_DISCREPANCY_REGISTER.md`](docs/reproducibility/03_DISCREPANCY_REGISTER.md). All 47 submissions are listed in [`submissions/submission_registry.csv`](submissions/submission_registry.csv).

## Run it

```bash
# the report PDF and the archived zips need Git LFS (git lfs install)
git clone https://github.com/Ayush-Mishra6343/CS781.git && cd CS781
pip install -r requirements.txt
python -m unittest discover tests/        # 107 tests, about a minute
```

**Data and weights.** The course data is on Hugging Face as [`Exploration-Lab/CS-781-Capstone`](https://huggingface.co/datasets/Exploration-Lab/CS-781-Capstone) (accept the dataset terms first). The trained weights are not in the repo (GitHub's file size limit) and are not published; [`checkpoints/CHECKPOINT_MANIFEST.csv`](checkpoints/CHECKPOINT_MANIFEST.csv) lists them with their SHA-256 hashes.

**Every phase** has `train.py`, `infer.py` and `evaluate.py` in `scripts/phase_0X/`. [`scripts/README.md`](scripts/README.md) says what each one does and how it was checked against the original run. The headline numbers:

```bash
# Phase 7 retrieval on the dev split (CPU, about a minute each)
python scripts/phase_07/infer.py --queries dev.json --candidates dev_candidates.json --method bm25       # 0.3613
python scripts/phase_07/infer.py --queries dev.json --candidates dev_candidates.json --method citations  # 0.4036
python scripts/phase_07/infer.py --queries dev.json --candidates dev_candidates.json --method fusion \
    --neural_preds E1_dev_predictions.json E4_dev_predictions.json                                      # 0.4125

# Phase 1 language model (about 5 minutes on a laptop GPU)
python scripts/phase_01/evaluate.py --checkpoint hybrid_model.pt --val_tokens val_tokens.bin             # perplexity 21.23
python scripts/phase_01/infer.py --checkpoint hybrid_model.pt --device cpu --target_words 40 --max_new_tokens 120 \
    --prompt "The appellant was convicted under Section 302 of the Indian Penal Code and"

# Phase 6 headnotes for the 100 test judgments (about 11 minutes on a laptop GPU); with the
# hand edits applied, the output is byte-identical to the archived file
python scripts/phase_06/infer.py --data_file test.json --v1_checkpoint v1_model.pt --v2_checkpoint v2_model.pt \
    --adapters v2_teacher_lora_best.pt --apply_manual_edits --output_file prediction.json
```

The notebooks in `notebooks/` are the original experiments. Each phase's `00_BEST_OFFICIAL_IMPLEMENTATION.ipynb` is the notebook I marked as best at the time; for several phases it is not the code behind the archived submission, and each `submissions/phase_0X/README.md` says what is. The main Phase 3, 4 and 5 notebooks were saved without outputs, and the Phase 1 notebook's saved outputs come from the full-attention run. The main Phase 5, 6 and 7 notebooks can't redo their predictions as saved, because some cells use names that no cell defines ([details](docs/reproducibility/04_NOTEBOOK_EXECUTION_AUDIT.md)); to rerun a phase, use its scripts.

## Limitations

- **Little was retrained.** The scripts were checked by rebuilding the archived files from the trained models, by retraining the Phase 3 taggers in full (each under 2 minutes) and by short training runs for the other phases. Full training of Phases 1, 2, 4, 5 and 6 was not repeated. The code that trained the two Phase 7 neural retrievers is not in the repo.
- **Some trained models were not kept.** The Phase 2 weights in the checkpoint list can no longer be found, the Phase 4 adapter weights were never saved, and the Phase 5 ensemble's members are lost. Those phases can be retrained, but their submitted files can't be rebuilt from models (the Phase 4 blend rebuilds from its saved probabilities).
- **Phase 2's scripts have only run on synthetic data** here; its course data was not on the machine used to check them.
- **Six of the 100 archived Phase 6 headnotes were edited by hand** to repair citations. The edits are listed in [`src/phase_06/cleaning.py`](src/phase_06/cleaning.py), and `--apply_manual_edits` applies them.
- **Some dev scores are optimistic.** The Phase 7 fusion weights (400, 80, 40), the neural retrievers' best epoch and the Phase 4 blend weights were chosen on the same dev set they are scored on. The hidden test scores are the fair numbers.
- **The citation matcher misses several common formats.** It does not read "(1990) 3 SCC 100", "[1965] 1 SCR 770", "[1953] SCR 1069" or the dotted "A.I.R. 1961 S.C. 751", among others: about 120 references in 30 of the 118 dev queries. It is kept as submitted so the results reproduce.

## What I did

- **The capstone, all seven phases:** design, implementation, training and evaluation, and all 47 Codabench submissions. I used ChatGPT and Antigravity for understanding concepts, discussing design and tuning choices, debugging, plots, code stubs and some of the code, checking results, and writing and organising the report and this repository, as declared in the [report](report/FINAL_REPORT.pdf) (pages 11 and 12).
- **A later revision, made with AI assistance:** scripts for every phase that run from the command line, rebuilt from the notebooks and the archived code; 107 tests (17 before); faster tokenizing and sampling with the same output; submission records corrected to match the archived files; and this README with its figures.

Repository layout: `src/` (models and shared code per phase), `scripts/` (train, infer and evaluate per phase), `notebooks/` (the original experiments), `submissions/` (all 47 submissions), `docs/` (phase write-ups and the record of corrections), `tests/`.

---

*Student coursework for CS781 at IIT Kanpur, shared for academic and portfolio use.*
