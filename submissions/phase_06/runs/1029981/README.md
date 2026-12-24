# Submission 1029981 (Phase 6: Judgment Summarization)

- **Submission ID:** `1029981`
- **Recorded date:** 2026-11-03 16:29 (as recorded; awaiting the Codabench screenshot)
- **Recorded score:** **0.8363** (BERTScore F1 on the 100 test judgments)
- **Status:** Selected

## What it was

Recorded as the selected Phase 6 submission, with `submission_phase_6_FINAL.zip`, the file archived in `best_official/` and in `artifacts/` here.

## Evidence

`scripts/phase_06/infer.py` rebuilds the archived file byte for byte from the models. But that file was written on 3 November between 17:13 and 17:15 local time, after this upload's recorded time (16:29), and it scores BERTScore F1 0.8223 on the first 100 of the 701 validation judgments (ROUGE-L 0.1753). For the three files whose portal scores the author's notes record, portal and validation scores agree within 0.0011. So 0.8363 probably belongs to a different upload; one candidate is `submission_V2_Encoder_KD_Precision.zip` (local validation 0.8368, made at 11:02 that day and still awaiting its score in the notes at 12:19). The Codabench screenshots will settle it.

## Files

- `artifacts/prediction.json`: the archived file (also in `best_official/`)
- `artifacts/submission.zip`, `artifacts/submission_phase_6_FINAL.zip`: Git LFS pointers to its 26,122-byte zip
- `artifacts/config.json`: the archived pipeline's settings
- `artifacts/val_metrics_ties_champion.json`: validation scores of a TIES-merged checkpoint that did not make the archived file (BERTScore F1 0.8207)

## Correction

Earlier records described Phase 6 as a 16-layer student distilled from Legal-RoBERTa-Large with MBR (consensus) decoding, scored by a composite of ROUGE-L and BERTScore, and the earlier uploads as InLegalBERT, RoBERTa-base, Legal-RoBERTa, Longformer (LED) and DeBERTa-v3 summarizers. The author's original Phase 6 code uses no outside language model except roberta-large inside BERTScore: every experiment starts from the author's own Phase 1 models (V1 to V4). The metric is BERTScore F1.
