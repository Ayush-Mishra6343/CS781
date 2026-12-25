# Submission 1018121 (Phase 6: Judgment Summarization)

- **Submission ID:** `1018121`
- **Recorded date:** 2026-11-01 15:15 (as recorded; awaiting the Codabench screenshot)
- **Recorded score:** **0.8316** (BERTScore F1 on the 100 test judgments)
- **Status:** Superseded

## What it was

Likely `submission_E2_V1_LoRA.zip` or its byte-identical copy `submission_V1_Wide.zip`: the Phase 1 V1 model with LoRA adapters (rank 16), greedy decoding, summaries of about 221 words. Local validation BERTScore F1 0.8323.

## Evidence

Five files are dated 29 October, before these five uploads: `submission_E1_V4_LoRMA.zip`, `submission_E2_V1_LoRA.zip`, `submission_E3_V2_Adapters.zip`, `submission_E4_V3_KD.zip` and `submission_V1_Wide.zip`, which is byte-identical to the E2 file. Ranked by the author's local validation BERTScore F1 (E2 0.8323, E1 0.8261, E3 0.8062, E4 0.7985), they fall in the same order as the five recorded scores (0.8316 twice, 0.8243, 0.8067, 0.7590), and the two identical files fit the two equal 0.8316 scores. The match is likely, not confirmed.

## Files

- The prediction file of this upload is not in the repository; the author's copy is on their own drive.

## Correction

Earlier records described Phase 6 as a 16-layer student distilled from Legal-RoBERTa-Large with MBR (consensus) decoding, scored by a composite of ROUGE-L and BERTScore, and the earlier uploads as InLegalBERT, RoBERTa-base, Legal-RoBERTa, Longformer (LED) and DeBERTa-v3 summarizers. The author's original Phase 6 code uses no outside language model except roberta-large inside BERTScore: every experiment starts from the author's own Phase 1 models (V1 to V4). The metric is BERTScore F1.
