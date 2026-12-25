# Phase 6: Judgment Summarization notebooks

| Notebook | What it is |
|:---|:---|
| `CS781_Phase6_Summarization_Deep16_KD_MBR.ipynb` | An earlier pipeline: the Phase 1 V1 model grown to 16 layers, rank-64 LoRA on all linear layers, distilled from V2, with a consensus (MBR) pick. Its saved outputs (a laptop RTX 4060 run) show the setup, the parameter counts, a results table (its numbers are typed into the code) and the packaging of `submission_V1_Deep16_KD_MBR2.zip` (0.8356 in the author's notes). The training ran elsewhere. As saved, its last cell can't write headnotes: it uses `device`, which no cell defines. |
| `00_BEST_OFFICIAL_IMPLEMENTATION.ipynb` | The same notebook under another name. It does not make the archived submission. |
| `historical_experiments/PHASE6_CHAMPIONSHIP_ANALYSIS.ipynb` | Tables and charts from the author's experiment results; it needs the original workspace's `src/` and `results/` and has no saved outputs. |

The archived submission was made by scripts, not a notebook; `scripts/phase_06/infer.py` rebuilds it. See
[`submissions/phase_06/README.md`](../../submissions/phase_06/README.md).
