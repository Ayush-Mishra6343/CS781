# Phase 6: the archived submission

The files here are kept as they were found. What each one is:

| File | What it is |
|:---|:---|
| `prediction.json` | 100 headnotes from the two-stage pipeline in the Phase 6 README (V2 evidence writer, then the Phase 1 V1 model), after six hand edits. `scripts/phase_06/infer.py --apply_manual_edits` rebuilds it byte for byte. |
| `submission.zip`, `submission_phase_6_FINAL.zip` | Git LFS pointers to the same 26,122-byte zip of `prediction.json` (the author's `submission_PURE_FINETUNED.zip`). |
| `config.json` | The pipeline's settings and its validation score. |
| `CS781_Phase6_Summarization_Deep16_KD_MBR.ipynb` | An earlier pipeline: V1 grown to 16 layers, rank-64 LoRA, distilled from V2, consensus (MBR) pick. Its saved output packages `submission_V1_Deep16_KD_MBR2.zip` (0.8356 in the author's notes), not this file. |
| `PHASE6_CHAMPIONSHIP_ANALYSIS.ipynb` | Tables and charts from the author's experiment results; it trains nothing and has no saved outputs. |
| `mbr_decoder.py` | Consensus (MBR) selection from earlier experiments; the archived pipeline decodes greedily and doesn't use it. |
| `ties_merged_champion.pt.MANIFEST.md` | Pointer to a TIES-merged checkpoint from 30 October; it did not make this file. |
| `val_metrics_ties_champion.json` | That checkpoint's scores on the 701 validation judgments: BERTScore F1 0.8207, ROUGE-L 0.1232. |

Recorded as submission 1029981 (0.8363, as recorded; awaiting the Codabench screenshot). This file was written at 17:13 to 17:15 on 3 November, after that
upload's recorded time, and scores BERTScore F1 0.8223 on the first 100 of the 701 validation judgments, so it is probably not the 0.8363 upload. See `../README.md`.
