# Submission 1021254 (Phase 6: Judgment Summarization)

- **Submission ID:** `1021254`
- **Recorded date:** 2026-11-02 19:10 (as recorded; awaiting the Codabench screenshot)
- **Recorded score:** **0.8356** (BERTScore F1 on the 100 test judgments)
- **Status:** Superseded

## What it was

One of the two files the author's notes score 0.8356: `submission_V1Wide_R64_MBR.zip` (V1 widened, rank-64 LoRA on all linear layers, consensus (MBR) pick among 6 candidates; dated 29 October; local validation 0.8366) or `submission_V1_Deep16_KD_MBR2.zip` (V1 grown to 16 layers, distilled from V2, MBR pick; dated 3 November 00:52; local validation 0.8367). The recorded date fits the first. Earlier records called this a four-model ensemble.

## Evidence

The author's notes of 3 November record portal scores for three files: 0.8362 for `submission_V2_Encoder_KD_MBR.zip` and 0.8356 for `submission_V1Wide_R64_MBR.zip` and `submission_V1_Deep16_KD_MBR2.zip`. The TIES-merged checkpoint described in earlier records scores BERTScore F1 0.8207 on the 701 validation judgments, so it is unlikely to be any of these uploads.

## Files

- The prediction file of this upload is not in the repository; the author's copy is on their own drive.

## Correction

Earlier records described Phase 6 as a 16-layer student distilled from Legal-RoBERTa-Large with MBR (consensus) decoding, scored by a composite of ROUGE-L and BERTScore, and the earlier uploads as InLegalBERT, RoBERTa-base, Legal-RoBERTa, Longformer (LED) and DeBERTa-v3 summarizers. The author's original Phase 6 code uses no outside language model except roberta-large inside BERTScore: every experiment starts from the author's own Phase 1 models (V1 to V4). The metric is BERTScore F1.
