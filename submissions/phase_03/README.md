# Phase 3: Rhetorical Role Prediction: Submissions Archive

Each sentence of a judgment gets one of 13 roles (Fact, Issue, ArgumentPetitioner, ArgumentRespondent, Statute,
Dissent, PrecedentReliedUpon, PrecedentNotReliedUpon, PrecedentOverruled, RulingByLowerCourt, RatioOfTheDecision,
RulingByPresentCourt, None). The judgments come from two domains, competition law (CL) and income tax (IT), with 40 training,
5 dev and 5 test judgments each. The score is macro-F1 over the 13 roles on the hidden test judgments.

- **Highest recorded score:** 0.4337 (submission 992721); the model is not identified and its file is not archived
- **Archived submission:** a vote of three V1 taggers, most likely submission 990317 (0.4292)
- **Best identified model:** the V1 context tagger, 0.4311 (987393)

## Submissions

| Submission | Recorded date | Score | Model | Note |
|:---:|:---:|:---:|:---|:---|
| [`987393`](runs/987393/) | 2026-10-14 09:15 | **0.4311** | V1 context tagger | Dev 0.3671. Best single tagger on the leaderboard. |
| [`987580`](runs/987580/) | 2026-10-14 13:40 | **0.3941** | V1 tagger picked by 5-fold cross-validation, refit on train+dev | Out-of-fold 0.3696, yet the lowest V1 score. |
| [`988322`](runs/988322/) | 2026-10-14 20:05 | **0.4278** | V1 context tagger, trained one more epoch at a low learning rate | Dev 0.4107 (+0.044), but the leaderboard score fell. |
| [`990317`](runs/990317/) | 2026-10-15 11:20 | **0.4292** | Vote of the three V1 taggers (most likely; the archived file) | Below its best member. |
| [`991789`](runs/991789/) | 2026-10-15 18:12 | **0.4144** | Not identified | Submitted after the vote; see the run's README. |
| [`992293`](runs/992293/) | 2026-10-15 22:30 | **0.3336** | Not identified | Submitted after the vote; see the run's README. |
| [`992567`](runs/992567/) | 2026-10-16 12:45 | **0.4311** | Not identified | Submitted after the vote; see the run's README. |
| [`992596`](runs/992596/) | 2026-10-16 14:10 | **0.4058** | Not identified | Submitted after the vote; see the run's README. |
| [`992721`](runs/992721/) | 2026-10-16 15:39 | **0.4337** | Not identified | Submitted after the vote; highest recorded score. |

Scores, dates and IDs are as recorded; awaiting the Codabench screenshot. Some recorded dates don't fit the files' own times (the vote's files are
from the evening of 15 October), so the screenshots are needed to settle them.

## How the archived file is matched

1. `best_official/prediction.json` equals the majority vote of the three taggers' saved test predictions
   (kept on the author's drive), using the notebook's tie rule: all 2,197 roles match, in the same document order.
2. Compressed as the notebook does it (`json.dump(..., indent=2)`, zip deflate), it is 1,557 bytes, the recorded size of
   `best_official/submission.zip`.
3. `scripts/phase_03/infer.py` rebuilds each tagger's saved test predictions from its checkpoint: all 2,197 roles for the
   continued tagger, 2,193 for the other two. The sentence vectors are computed in half precision, and on a different GPU
   a few roles near a tie flip. The vote then matches 2,192 of the 2,197 archived roles.
4. `v1_ensemble.zip` (8,174 bytes, in `best_official/`, `results/phase_03/` and `runs/992721/artifacts/`) is a zip of the
   vote's whole run folder, not a submission.

## What the scores show

- **Context helps.** Classifying each sentence on its own reached dev macro-F1 0.3038 (baseline notebook) and 0.2952
  (V1 fine-tuned with CL/IT-balanced batches); reading the whole judgment with the BiLSTM tagger on frozen V1 vectors
  reached 0.3671.
- **Dev gains didn't carry over.** The continued tagger gained 0.044 on dev but lost 0.003 on the leaderboard, and the
  cross-validated tagger matched the context tagger out-of-fold but scored 0.037 lower on the test set. With 10 dev
  judgments, small dev differences are mostly noise.
- **The vote trailed its best member** (0.4292 against 0.4311). On dev too, the vote (0.4060) is below the continued
  tagger (0.4100), even though one member was trained on dev.
- **Two roles never occur in the dev split** (Dissent, PrecedentOverruled), so dev macro-F1 over 13 roles can't exceed
  11/13 = 0.85. ArgumentPetitioner is the weakest frequent role (dev F1 0.27 to 0.29 over 400 sentences).
- **Adapters on V2** (from its run folder on the author's drive, dev macro-F1): LoRMA+ 0.3696, LoRA 0.3661, LoRMA+ with
  distillation 0.3255, BitFit 0.2790. Which of these reached the leaderboard is not recorded.

## Rerunning it

```bash
# 1. Train the three taggers (the sentence vectors are computed once and cached)
python scripts/phase_03/train.py --recipe context --base_checkpoint v1_model.pt
python scripts/phase_03/train.py --recipe continue --init_checkpoint checkpoints/phase_03/phase3_context.pt --base_checkpoint v1_model.pt
python scripts/phase_03/train.py --recipe refit --base_checkpoint v1_model.pt
# 2. Vote on the test judgments and package the file for Codabench
python scripts/phase_03/infer.py --base_checkpoint v1_model.pt --checkpoints checkpoints/phase_03/phase3_context.pt \
    checkpoints/phase_03/phase3_continue.pt checkpoints/phase_03/phase3_refit.pt --output_zip results/phase_03/rebuilt_submission.zip
# 3. Check the file is complete (test labels are private; with --split dev, infer.py and evaluate.py score the dev split)
python scripts/phase_03/evaluate.py --prediction results/phase_03/rebuilt/prediction.json --split test
```

Put the course's `CL_*.json`, `IT_*.json` and `label_vocab.json` in `data/phase_03/` first. The archived
`results/phase_03/submission.zip` is left alone: the rebuilt zip gets its own name. On a laptop RTX 4060 the first run
takes about 2 minutes, most of it computing the sentence vectors, which are then cached; the continuation takes 15 s
and the refit 39 s. A fresh run gives different taggers (random start): one such run
reached dev 0.3817 (context) and 0.4088 (continued), and its vote shares 1,851 of 2,197 test roles with the archived file.

## Correction

Earlier records described the Phase 3 runs as Legal-RoBERTa, InLegalBERT and Longformer models, LoRA/LoRMA/BitFit ensembles with asymmetric or BCE losses, and a 7-role task. No Phase 3 notebook uses any of those models, losses or ensembles; every one starts from the author's own Phase 1 models (V1, V2, V3 or the hybrid), as the course requires, and the task has 13 roles. The notebook once stored in `best_official/` as `CS781_Phase3_PEFT_LoRA_LoRMA_BitFit.ipynb` was the course's
Assignment 4 (GPT-2 on IMDb sentiment), not this task, and has been removed. 0.8872, quoted before as a Phase 3 result, is not a Phase 3 score.
