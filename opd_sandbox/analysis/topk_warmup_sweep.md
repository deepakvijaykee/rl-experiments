# Top-k warmup sweep

Since 100 full-vocabulary steps is still inside the warmup-erasure zone ([`topk_cold_start.md`](topk_cold_start.md)), this sweep varies warmup from 0 to 250 steps (out of 300) at two structurally different truncation widths on the 9-action `reversal` task: $k=4$, which keeps less than half of the vocabulary, and $k=8$, which drops only a single token and acts as a mild regularizer. Comparing both side by side separates truncation severity from warmup duration and reveals which switch-time diagnostics genuinely predict safe switching.

## Reproduction

Run from the repository root (about 238 seconds locally; writes `opd_sandbox/analysis/results/topk_warmup_sweep.csv`, `opd_sandbox/analysis/results/topk_warmup_sweep.png`, and per-variant CSVs):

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

## Final error by truncation width

Step-300 greedy test error and entropy (mean (sample SD) across three seeds):

| Top-k | Warmup steps | Final test error | Final entropy |
| ---: | ---: | ---: | ---: |
| full vocab | all | 0.0022 (0.0020) | 0.0682 (0.0298) |
| 4 | 0 | 0.8484 (0.0142) | 2.1972 (0.0000) |
| 4 | 50 | 0.7760 (0.0122) | 2.1972 (0.0000) |
| 4 | 100 | 0.7068 (0.0435) | 1.9846 (0.0153) |
| 4 | 150 | 0.7148 (0.0318) | 2.0090 (0.0510) |
| 4 | 200 | 0.6131 (0.0688) | 1.9049 (0.0580) |
| 4 | 250 | 0.0079 (0.0064) | 0.1808 (0.1172) |
| 8 | 0 | 0.3322 (0.0259) | 0.9376 (0.0476) |
| 8 | 50 | 0.3029 (0.0492) | 0.8470 (0.1497) |
| 8 | 100 | 0.1643 (0.1480) | 0.5225 (0.3742) |
| 8 | 150 | 0.0279 (0.0369) | 0.1882 (0.1468) |
| 8 | 200 | 0.0022 (0.0023) | 0.0779 (0.0342) |
| 8 | 250 | 0.0011 (0.0010) | 0.0692 (0.0327) |

The stability threshold shifts sharply with truncation width. Mild truncation ($k=8$) crosses its transition around 100–150 warmup steps, showing the classic high seed-to-seed variance right on the boundary at 100 steps (0.1480 SD on error, 0.3742 on entropy) before snapping cleanly to full-vocabulary performance by 200 steps (0.0022 error, 0.0023 SD). Aggressive truncation ($k=4$) fails everywhere through 200 steps and converges only after 250 warmup steps. Treating both widths as a single "top-k" lever averages across qualitatively different dynamics.

## Switch-point state and post-switch change

To design an online switch rule, we only have metrics measured *before* the first truncated update. Because both widths share the same full-vocabulary warmup, behavioral metrics at the switch are identical:

| Warmup steps | Switch error | Top-1 agreement | Reward | Reverse KL |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.8773 | 0.1009 | 0.1055 | 5.9596 |
| 50 | 0.7495 | 0.2402 | 0.1465 | 5.5967 |
| 100 | 0.6160 | 0.3691 | 0.2949 | 4.8203 |
| 150 | 0.5830 | 0.4160 | 0.3294 | 4.5964 |
| 200 | 0.5144 | 0.4824 | 0.4069 | 4.1331 |
| 250 | 0.2620 | 0.7318 | 0.6842 | 2.2702 |

Support mass on the student's top-$k$ set right at the switch:

| Top-k | Warmup steps | Student top-k mass | Teacher mass on student top-k |
| ---: | ---: | ---: | ---: |
| 4 | 0 | 0.6653 | 0.4622 |
| 4 | 50 | 0.6024 | 0.6976 |
| 4 | 100 | 0.7869 | 0.7906 |
| 4 | 150 | 0.8597 | 0.8550 |
| 4 | 200 | 0.8914 | 0.8966 |
| 4 | 250 | 0.9626 | 0.9636 |
| 8 | 0 | 0.9595 | 0.8893 |
| 8 | 50 | 0.9641 | 0.9999 |
| 8 | 100 | 0.9764 | 0.9986 |
| 8 | 150 | 0.9839 | 0.9953 |
| 8 | 200 | 0.9879 | 0.9979 |
| 8 | 250 | 0.9972 | 0.9992 |

Finally, subtracting switch error from final error isolates whether the truncated phase helped or hurt:

| Top-k | Warmup steps | Error change after switch |
| ---: | ---: | ---: |
| 4 | 0 | -0.0289 |
| 4 | 50 | +0.0265 |
| 4 | 100 | +0.0907 |
| 4 | 150 | +0.1318 |
| 4 | 200 | +0.0988 |
| 4 | 250 | -0.2541 |
| 8 | 0 | -0.5451 |
| 8 | 50 | -0.4466 |
| 8 | 100 | -0.4518 |
| 8 | 150 | -0.5551 |
| 8 | 200 | -0.5122 |
| 8 | 250 | -0.2609 |

For $k=8$, switching improves the model at every warmup length because dropping only one of nine tokens rarely excludes the target once minimal training has occurred. For $k=4$, switching anywhere between 50 and 200 steps actively degrades the model (+0.03 to +0.13 error), reproducing the warmup-erasure regime across four consecutive checkpoints before flipping sharply at 250 steps (-0.2541 error down to 0.0079).

## Why retained teacher mass alone misleads

The most revealing row in this sweep is $k=4$ at 200 warmup steps. By step 200, the student's top-4 already captures 0.8966 of teacher mass and holds 0.8914 of student mass. On support-geometry numbers alone, the switch looks completely safe, yet switching still degrades error by +0.0988 to a final 0.6131. Fifty steps later, top-1 agreement jumps from 0.4824 to 0.7318 and reward from 0.4069 to 0.6842, and the truncated phase converges immediately.

The reason follows directly from the reverse-KL gradient $\sum_{a \in S_k} \pi_{\text{student}}(a)(\log \pi_{\text{student}}(a) - \log \pi_{\text{teacher}}(a) + 1)\nabla_\theta \log \pi_{\text{student}}(a)$. Merely placing the target token somewhere inside a four-token set does not make it win the gradient balance when the student still spreads its own mass broadly across the other three wrong tokens in $S_k$. Because each wrong token carries a much larger positive log-ratio weight than the target's negative weight, the retained wrong tokens continue pushing mass out of $S_k$ until the student already concentrates enough of its own probability $\pi_{\text{student}}(a^*)$ onto the teacher's preferred token. Behavioral alignment (top-1 agreement and sampled reward) tracks that concentration; support mass and tie-sensitive `Overlap@4` do not.

The step thresholds themselves belong to this 9-action toy and compute budget, but the structural lesson transfers: narrower truncation demands stricter behavioral concentration before switching, and high retained teacher mass alone is never sufficient evidence that truncation will preserve the teacher's corrective direction.
