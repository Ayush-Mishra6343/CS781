# Phase 3: Rhetorical Role Prediction (RR)

- **Task:** give each sentence of a judgment one of 13 roles (Fact, Issue, the two argument roles, Statute, precedents, the ruling and reasoning, None), in competition-law (CL) and income-tax (IT) judgments
- **Metric:** macro-F1 over the 13 roles
- **Highest recorded score:** **0.4337** (as recorded; awaiting the Codabench screenshot); the model is not identified
- **Archived submission:** a majority vote of three taggers built on the frozen Phase 1 V1 model, most likely 0.4292

## Where things are

- Train, predict and score: [`scripts/phase_03/`](../../scripts/phase_03/)
- Model and data code: [`src/phase_03/`](../../src/phase_03/) (`features.py`, `context_model.py`, `training.py`, `vote.py`, `metrics.py`, `data.py`)
- All submissions: [`submissions/phase_03/`](../../submissions/phase_03/)
- Notebooks: [`notebooks/phase_03_rhetorical_role_classification/`](../../notebooks/phase_03_rhetorical_role_classification/)

## How it works

1. The frozen V1 model reads each sentence on its own (at most 512 tokens) and its final state at the last token becomes
   the sentence's vector. The vectors are computed once and cached.
2. A two-layer bidirectional LSTM reads a judgment's vectors in order and scores the 13 roles for each sentence, so a
   sentence's neighbours help decide its role.
3. Three taggers are trained this way (from scratch; continued at a low learning rate; refit on train+dev) and vote.
