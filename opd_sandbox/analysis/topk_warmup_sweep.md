# Top-k warmup sweep

Since 100 full-vocab warmup steps still leaves $k = 4$ losing accuracy after switching ([`topk_cold_start.md`](topk_cold_start.md)), we sweep `warmup_steps` across 0, 50, 100, 150, 200, and 250 out of 300 steps on the 9-token `reversal` task. We compare two truncation widths: $k = 4$, which keeps under half the vocabulary, and $k = 8$, which drops only one token. Comparing both widths side by side locates the stability threshold and tests which pre-switch metric predicts whether truncation will help or hurt.

## Final outcomes and post-switch change

Step-300 greedy evaluation (`mean (sample SD)` across three seeds), paired with the net error change from the switch point to step 300 (`final error - switch error`, where negative means the truncated phase helped):

| Top-k | Warmup steps | Final test error | Final entropy | Error change after switch |
| ---: | ---: | ---: | ---: | ---: |
| full vocab | all | 0.0022 (0.0020) | 0.0682 (0.0298) | n/a |
| 4 | 0 | 0.8484 (0.0142) | 2.1972 (0.0000) | -0.0289 |
| 4 | 50 | 0.7760 (0.0122) | 2.1972 (0.0000) | +0.0265 |
| 4 | 100 | 0.7068 (0.0435) | 1.9846 (0.0153) | +0.0907 |
| 4 | 150 | 0.7148 (0.0318) | 2.0090 (0.0510) | +0.1318 |
| 4 | 200 | 0.6131 (0.0688) | 1.9049 (0.0580) | +0.0988 |
| 4 | 250 | 0.0079 (0.0064) | 0.1808 (0.1172) | -0.2541 |
| 8 | 0 | 0.3322 (0.0259) | 0.9376 (0.0476) | -0.5451 |
| 8 | 50 | 0.3029 (0.0492) | 0.8470 (0.1497) | -0.4466 |
| 8 | 100 | 0.1643 (0.1480) | 0.5225 (0.3742) | -0.4518 |
| 8 | 150 | 0.0279 (0.0369) | 0.1882 (0.1468) | -0.5551 |
| 8 | 200 | 0.0022 (0.0023) | 0.0779 (0.0342) | -0.5122 |
| 8 | 250 | 0.0011 (0.0010) | 0.0692 (0.0327) | -0.2609 |

Truncation width shifts the stability threshold sharply. Mild truncation ($k = 8$) improves the model from every switch point, crosses its transition around 100–150 warmup steps, and matches full-vocab accuracy by 200 warmup steps (0.0022). Seed-to-seed variance spikes right on that boundary at step 100 (0.1480 SD on error, 0.3742 on entropy). Aggressive truncation ($k = 4$) degrades accuracy at every warmup from 50 through 200 steps (+0.03 to +0.13 regression) before flipping sharply at 250 warmup steps (-0.2541 drop down to 0.0079).

## Switch-point state: why 90% teacher coverage still fails

To choose a switch point online, you only see metrics measured *before* turning truncation on. Because both widths share identical full-vocab warmup weights up to the switch, we can read accuracy and top-k probability coverage side by side on the same six rows:

| Warmup | Switch err | Top-1 | Reward | Rev KL | $k=4$ stud. mass | $k=4$ teach. mass | $k=8$ stud. mass | $k=8$ teach. mass |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.8773 | 0.1009 | 0.1055 | 5.9596 | 0.6653 | 0.4622 | 0.9595 | 0.8893 |
| 50 | 0.7495 | 0.2402 | 0.1465 | 5.5967 | 0.6024 | 0.6976 | 0.9641 | 0.9999 |
| 100 | 0.6160 | 0.3691 | 0.2949 | 4.8203 | 0.7869 | 0.7906 | 0.9764 | 0.9986 |
| 150 | 0.5830 | 0.4160 | 0.3294 | 4.5964 | 0.8597 | 0.8550 | 0.9839 | 0.9953 |
| 200 | 0.5144 | 0.4824 | 0.4069 | 4.1331 | 0.8914 | 0.8966 | 0.9879 | 0.9979 |
| 250 | 0.2620 | 0.7318 | 0.6842 | 2.2702 | 0.9626 | 0.9636 | 0.9972 | 0.9992 |

> **Note on row 0:** At random initialization, $O(1)$ transformer logits put 0.6653 probability in the student's top-4. Running cold $k = 4$ truncation flattens that probability down to near-uniform (0.4469, compared with exact $4/9 \approx 0.4444$) in [`topk_stability.md`](topk_stability.md).

Compare rows 200 and 250 for $k = 4$. At 200 warmup steps, the student's top-4 already covers 0.8966 of teacher probability and holds 0.8914 of student probability. On coverage numbers alone, the switch looks safe. Yet turning on $k = 4$ truncation still adds +0.0988 error and finishes at 0.6131. Fifty steps later, top-1 agreement jumps from 0.4824 to 0.7318 (reward 0.4069 to 0.6842), and the exact same truncated objective converges cleanly to 0.0079.

The truncated reverse-KL gradient explains why coverage misleads:

```math
\nabla_\theta \mathcal{L}_k = \sum_{a \in S_k} \pi_\theta(a)\,\bigl(\log \pi_\theta(a) - \log \pi_{\text{teacher}}(a) + 1\bigr)\,\nabla_\theta \log \pi_\theta(a)
```

Having the target token $a^{\ast}$ *somewhere* inside a four-token mask is not enough if $\pi_\theta$ still spreads half its probability across the other three wrong tokens in $S_k$. Because each wrong token carries a far larger positive log-ratio weight than the target's negative weight, those three wrong tokens keep draining probability out of $S_k$ until $\pi_\theta(a^{\ast})$ itself dominates the top-4 sum. Top-1 agreement and sampled reward track that concentration, while top-k teacher coverage alone does not.

So far, every run has used a sharp one-hot teacher and student-selected masks. Next, [`soft_teacher_topk.md`](soft_teacher_topk.md) replaces the one-hot teacher with a graded soft teacher and compares `student`, `teacher`, and `intersection` masks.

## Reproduction

Runs from the repository root in about 238 seconds locally, writing `opd_sandbox/analysis/results/topk_warmup_sweep.csv`, `topk_warmup_sweep.png`, and per-variant CSVs:

```bash
python -m opd_sandbox.experiments.topk_warmup_sweep \
  --top_ks 4,8 \
  --warmup_steps 0,50,100,150,200,250 \
  --num_steps 300 \
  --eval_every 10 \
  --batch_size 64 \
  --num_seeds 3 \
  --vocab_size 8 \
  --seq_len 8 \
  --overlap_k 4 \
  --output_dir opd_sandbox/analysis/results
```
