# Phase 6: Judgment Summarization

- **Task:** write a headnote for each of 100 Supreme Court judgments
- **Metric:** BERTScore F1 against the hidden reference headnotes
- **Highest recorded score:** 0.8363 (submission 1029981, awaiting the Codabench screenshot); best identified upload 0.8362 (1026947)
- **Archived pipeline:** V2 with LoRA adapters writes an evidence block, the Phase 1 V1 model writes the headnote, clean-up, six hand edits; BERTScore F1 0.8223 on the first 100 of the 701 validation judgments

## Code

- [`scripts/phase_06/train.py`](../../scripts/phase_06/train.py): trains V2's evidence adapters
- [`scripts/phase_06/infer.py`](../../scripts/phase_06/infer.py): writes the headnotes; rebuilds the archived file byte for byte
- [`scripts/phase_06/evaluate.py`](../../scripts/phase_06/evaluate.py): BERTScore F1 and ROUGE on validation judgments
- [`src/phase_06/`](../../src/phase_06/): V2 model, adapters, packing, prompt, decoding and clean-up
- Submissions and findings: [`submissions/phase_06/`](../../submissions/phase_06/)
