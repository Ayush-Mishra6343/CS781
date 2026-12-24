# Submission 1026947 (Phase 6: Judgment Summarization)

- **Submission ID:** `1026947`
- **Recorded date:** 2026-11-03 11:45 (as recorded; awaiting the Codabench screenshot)
- **Recorded score:** **0.8362** (BERTScore F1 on the 100 test judgments)
- **Status:** Superseded

## What it was

`submission_V2_Encoder_KD_MBR.zip` (dated 2 November 08:07): the widened V1 model with rank-64 LoRA on all linear layers, distilled from the V2 model, then a consensus (MBR) pick among candidate summaries. The author's notes of 3 November give this ID and score to that file; its local validation BERTScore F1 was 0.8363. Earlier records called this a TIES-merged model.

## Evidence

The author's notes of 3 November record portal scores for three files: 0.8362 for `submission_V2_Encoder_KD_MBR.zip` and 0.8356 for `submission_V1Wide_R64_MBR.zip` and `submission_V1_Deep16_KD_MBR2.zip`. The TIES-merged checkpoint described in earlier records scores BERTScore F1 0.8207 on the 701 validation judgments, so it is unlikely to be any of these uploads.

## Files

- The prediction file of this upload is not in the repository; the author's copy is on their own drive.

## Correction

Earlier records described Phase 6 as a 16-layer student distilled from Legal-RoBERTa-Large with MBR (consensus) decoding, scored by a composite of ROUGE-L and BERTScore, and the earlier uploads as InLegalBERT, RoBERTa-base, Legal-RoBERTa, Longformer (LED) and DeBERTa-v3 summarizers. The author's original Phase 6 code uses no outside language model except roberta-large inside BERTScore: every experiment starts from the author's own Phase 1 models (V1 to V4). The metric is BERTScore F1.
