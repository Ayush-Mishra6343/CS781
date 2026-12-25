# Phase 6: Judgment Summarization: Submissions Archive

Write a headnote (the summary printed above a reported judgment) for each of 100 Indian Supreme Court judgments.
The training set has 7,030 judgments with their headnotes; the median judgment runs to 3,172 words and the median
headnote to 628. Codabench scores the headnotes by BERTScore F1 against the hidden reference headnotes.

- **Highest recorded score:** 0.8363 (submission 1029981); the file is not identified
- **Best identified upload:** 0.8362 (1026947), a widened V1 model distilled from V2 with a consensus (MBR) pick
- **Archived file:** the two-stage V2 + V1 pipeline below; BERTScore F1 0.8223 on the first 100 of the 701 validation judgments

## Submissions

| Submission | Recorded date | Score | Model | Note |
|:---:|:---:|:---:|:---|:---|
| [`1018033`](runs/1018033/) | 2026-11-01 09:20 | **0.8243** | V4 model with LoRMA adapters (likely) | Short summaries (about 136 words). |
| [`1018076`](runs/1018076/) | 2026-11-01 12:40 | **0.8316** | V1 with LoRA adapters (likely) | Same score as 1018121: likely the same file uploaded twice. |
| [`1018121`](runs/1018121/) | 2026-11-01 15:15 | **0.8316** | V1 with LoRA adapters (likely) | Same score as 1018076: likely the same file uploaded twice. |
| [`1018145`](runs/1018145/) | 2026-11-01 18:30 | **0.8067** | V2 with bottleneck adapters (likely) | Short summaries (about 141 words). |
| [`1018152`](runs/1018152/) | 2026-11-01 22:05 | **0.7590** | 6-layer student distilled from V3 (likely) | Lowest score; the summaries repeat heavily. |
| [`1021254`](runs/1021254/) | 2026-11-02 19:10 | **0.8356** | Widened or 16-layer V1 with an MBR pick (one of two files) | MBR picks scored below their validation (0.8366 and 0.8367). |
| [`1026947`](runs/1026947/) | 2026-11-03 11:45 | **0.8362** | Widened V1 distilled from V2, with an MBR pick (author's notes) | Best identified upload; validation 0.8363. |
| [`1029981`](runs/1029981/) | 2026-11-03 16:29 | **0.8363** | Recorded as the selected submission (file not identified) | The archived file probably isn't this upload (see the Phase 6 README). |

Scores, dates and IDs are as recorded; awaiting the Codabench screenshot. "Likely" marks a match made from the files and the author's notes, not from the
portal; the recorded dates don't always fit the files' own times, so the screenshots are needed to settle them.

## The archived pipeline

1. **Evidence (V2).** The judgment is packed to 512 tokens: whole sentences from the start (two thirds of the budget)
   and from the end (one third). The Phase 1 V2 encoder-decoder, with LoRA adapters trained for this task, writes a
   draft summary greedily (up to 220 tokens). Fixed rules file the draft under nine headings: disposition, legal
   issues, principal holdings, ratio decidendi, court reasoning, statutes and citations, essential facts, procedural
   history and limitations. The legal issues, procedural history and limitations are the same sentence for every
   judgment.
2. **Headnote (V1).** The Phase 1 V1 model reads a prompt of at most 720 tokens: a task line, the judgment packed to
   500 tokens and the evidence (at most 180 tokens). It writes up to 260 tokens greedily, with a repetition penalty
   (1.12) and no repeated 3-word sequence, and the text is cut back to its last full sentence if that keeps 82% of it.
3. **Clean-up.** Dangling numbering and "HELD:" endings are dropped, open brackets are closed or cut, and each
   headnote ends with a full stop.
4. **Hand edits.** Six headnotes were then edited by hand to repair broken citations. One edit (judgment 232) adds a
   page number, "23]", that the model did not write. The edits are listed in `src/phase_06/cleaning.py`.

## How the archived file is matched

1. Run from the models (V2 with the submitted adapters, then V1), `scripts/phase_06/infer.py --apply_manual_edits`
   writes a `prediction.json` that is byte-identical to `best_official/prediction.json` (on Windows; elsewhere only
   the line endings differ). All 100 evidence blocks and all 100 raw headnotes match the submitted run's saved
   intermediate files. On a laptop RTX 4060 it takes about
   11 minutes (4 for the evidence, 7 for the headnotes).
2. Without `--apply_manual_edits`, exactly 6 of the 100 headnotes differ: the hand-edited ones.
3. The archived zips are byte-identical to the author's `submission_PURE_FINETUNED.zip` and
   `submission_phase_6_FINAL.zip`, both written on 3 November at 17:15 local time.

## Findings

- **The archived file is probably not the 0.8363 upload.** It was written after 1029981's recorded time (16:29) and
  scores BERTScore F1 0.8223 on the first 100 of the 701 validation judgments (ROUGE-L 0.1753). For the three files whose portal scores the author's notes record, portal and
  validation scores agree within 0.0011. One candidate for 0.8363 is `submission_V2_Encoder_KD_Precision.zip` (local
  validation 0.8368, made that morning and still awaiting its score at 12:19).
- **The V1 fine-tune was never used.** Stage 2 was meant to use V1 fine-tuned on judgment + evidence → headnote. That
  run saved only weights whose names contain "lora_", but its adapter layers are named `A` and `B`, so the saved file
  holds no weights (1,140 bytes). Loading it changes nothing: V1 as trained in Phase 1 reproduces the submitted
  headnotes exactly. `src/phase_06/lora.py` saves by the right names and refuses to load an empty file.
- **Its validation score was not a fair test.** The 0.8367 recorded for that fine-tune built the validation
  evidence from the reference headnotes, which aren't available at test time.
- **Only the evidence writer was trained.** V2's adapters (4,967,424 values) were trained for one epoch on 6,327
  judgments, holding out 701 for validation; `scripts/phase_06/train.py` reruns that recipe.
- **What helped, from the author's notes** (validation BERTScore F1 on the 701 judgments; not rerun here): V1 with
  LoRA 0.8323; widened V1 with LoRA 0.8348; the same distilled from V2 0.8363; grown to 16 layers and distilled
  0.8367; an MBR pick among 6 candidates 0.8366. Longer outputs did not lift the portal score (0.8356 for both MBR files).

## Rerunning it

```bash
# 1. (Optional) Retrain V2's evidence adapters: 395 updates over 6,327 judgments
python scripts/phase_06/train.py --v2_checkpoint v2_model.pt --data_file train.json
# 2. Write the 100 test headnotes and package them for Codabench
python scripts/phase_06/infer.py --data_file test.json --v1_checkpoint v1_model.pt --v2_checkpoint v2_model.pt \
    --adapters checkpoints/phase_06/phase6_v2_evidence_lora.pt --output_zip results/phase_06/rebuilt/submission.zip
# 3. Score headnotes for validation judgments (the test headnotes are private)
python scripts/phase_06/infer.py --data_file train.json --split val --limit 100 --v1_checkpoint v1_model.pt \
    --v2_checkpoint v2_model.pt --adapters checkpoints/phase_06/phase6_v2_evidence_lora.pt \
    --output_file results/phase_06/rebuilt/val_prediction.json
python scripts/phase_06/evaluate.py --prediction results/phase_06/rebuilt/val_prediction.json --data_file train.json
```

`train.json` and `test.json` are the course files; `v1_model.pt` and `v2_model.pt` are the Phase 1 checkpoints.
Add `--apply_manual_edits` to step 2 to reproduce the archived file exactly. Rebuilt files go to
`results/phase_06/rebuilt/`, so the archived files in `results/phase_06/` are left alone. `infer.py` saves its
progress every 10 judgments and resumes from it; delete its cache files after changing a model. A 20-update check of step 1 lowered the held-out loss on 50
validation judgments from 3.7453 to 3.7066.

## Correction

Earlier records described Phase 6 as a 16-layer student distilled from Legal-RoBERTa-Large with MBR (consensus) decoding, scored by a composite of ROUGE-L and BERTScore, and the earlier uploads as InLegalBERT, RoBERTa-base, Legal-RoBERTa, Longformer (LED) and DeBERTa-v3 summarizers. The author's original Phase 6 code uses no outside language model except roberta-large inside BERTScore: every experiment starts from the author's own Phase 1 models (V1 to V4). The metric is BERTScore F1. The notebook kept as the "best official implementation" packages `submission_V1_Deep16_KD_MBR2.zip`
(0.8356 in the author's notes), not the archived file.
