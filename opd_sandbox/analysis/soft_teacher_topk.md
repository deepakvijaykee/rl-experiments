# Soft-teacher top-k masks

The first four OPD runs used a smoothed one-hot teacher: one sharp target token and a flat uniform floor over all wrong tokens. Real distillation teachers spread probability across plausible alternatives, and practitioners also choose *which* top-k token set to sum over.

Here we switch to `soft_reversal` on the same 9-token setup (`vocab_size=8` content tokens `0..7` plus `<sep>`). For target token $y$, each content token $a$ in `0..7` receives an unnormalized weight decaying with cyclic distance $d_{\text{cyc}}(a, y)$ modulo 8 at temperature $\tau$ (`--teacher_temperature`):

```math
w(a \mid y) = \exp\!\left(-\frac{d_{\text{cyc}}(a, y)}{\tau}\right)\bigl(1 + 10^{-3} a\bigr) \quad (a \in \{0, \dots, 7\}), \qquad w(\text{sep} \mid y) = 0.02
```

The tiny $10^{-3} a$ factor breaks symmetric ties, and weights are normalized over all 9 tokens. We test two teacher temperatures ($\tau = 1.0$ and $\tau = 0.5$) and compare three unnormalized $k = 4$ masks:

- `student`: the student's top-4 tokens.
- `teacher`: the teacher's top-4 tokens.
- `intersection`: tokens present in both top-4 sets.

## Broad soft teacher ($\tau = 1.0$): full-vocab stalls and teacher top-4 hits 1.0000 error

Step-300 greedy evaluation (`mean (sample SD)` across three seeds):

| Mask | Warmup steps | Final test error | Final entropy |
| --- | ---: | ---: | ---: |
| full vocab | all | 0.5112 (0.0993) | 1.9169 (0.0676) |
| student | 0 | 0.8351 (0.0151) | 2.1972 (0.0000) |
| student | 100 | 0.7288 (0.0245) | 2.1972 (0.0000) |
| student | 200 | 0.6945 (0.0058) | 2.1968 (0.0000) |
| student | 250 | 0.7160 (0.0100) | 2.1945 (0.0008) |
| teacher | 0 | 1.0000 (0.0000) | 1.8517 (0.0075) |
| teacher | 100 | 0.9999 (0.0002) | 1.8601 (0.0114) |
| teacher | 200 | 1.0000 (0.0000) | 1.8572 (0.0282) |
| teacher | 250 | 0.9173 (0.0639) | 2.0375 (0.0306) |
| intersection | 0 | 1.0000 (0.0000) | 1.7644 (0.0462) |
| intersection | 100 | 1.0000 (0.0000) | 2.0131 (0.0192) |
| intersection | 200 | 0.8585 (0.0135) | 2.1413 (0.0410) |
| intersection | 250 | 0.7424 (0.0143) | 2.1577 (0.0195) |

Even exact full-vocab reverse KL stalls at 0.5112 error in 300 steps despite 100% teacher argmax accuracy. Broadening $\pi_{\text{teacher}}$ compresses $\log \pi_{\text{teacher}}(a)$ differences across nearby tokens and weakens the gradient toward the target. Worse, `teacher` and `intersection` masks collapse all the way to 1.0000 error with lower entropy (1.76–1.86), below both random error (0.88) and their warmup checkpoint (0.61). Gradient descent actively pushed the student's argmax off the target onto an excluded token.

## Sharper soft teacher ($\tau = 0.5$): the cold-start ranking flips

Step-300 greedy evaluation (`mean (sample SD)` across three seeds):

| Mask | Warmup steps | Final test error | Final entropy |
| --- | ---: | ---: | ---: |
| full vocab | all | 0.2658 (0.0476) | 1.3172 (0.0428) |
| student | 0 | 0.8471 (0.0236) | 2.1972 (0.0000) |
| student | 100 | 0.7292 (0.0079) | 2.1971 (0.0000) |
| student | 200 | 0.7085 (0.0329) | 2.1666 (0.0301) |
| student | 250 | 0.6773 (0.0204) | 2.1519 (0.0133) |
| teacher | 0 | 0.6768 (0.0022) | 1.9047 (0.0052) |
| teacher | 100 | 0.6836 (0.0098) | 1.9455 (0.0061) |
| teacher | 200 | 0.6651 (0.0337) | 1.9887 (0.0102) |
| teacher | 250 | 0.7358 (0.0270) | 2.0624 (0.0168) |
| intersection | 0 | 0.6631 (0.0109) | 2.1002 (0.0091) |
| intersection | 100 | 0.6358 (0.0043) | 2.1744 (0.0009) |
| intersection | 200 | 0.6394 (0.0380) | 2.1768 (0.0104) |
| intersection | 250 | 0.7131 (0.0435) | 2.1792 (0.0106) |

Halving teacher temperature nearly halves full-vocab error (0.2658) and reverses the cold-start order. At 0 warmup, `teacher` (0.6768) and `intersection` (0.6631) clearly beat `student` (0.8471). After 250 warmup steps, the order flips back slightly (`student` at 0.6773 ahead of `intersection` at 0.7131 and `teacher` at 0.7358), while none of the $k = 4$ masks matches full-vocab reverse KL within 300 steps.

Switch-point diagnostics show that top-k probability coverage still fails to pick the winner in either regime. Under the broad teacher at 250 warmup steps (identical pre-switch checkpoint), `teacher` covers the most teacher probability (0.8727) yet finishes worst (0.9173 error):

| Mask ($\tau = 1.0$, warm 250) | Switch error | Top-1 | Reward | Student mass | Teacher mass | Mask size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| student | 0.6075 | 0.4004 | 0.1738 | 0.6943 | 0.6782 | 4.0000 |
| teacher | 0.6075 | 0.4004 | 0.1738 | 0.5981 | 0.8727 | 4.0000 |
| intersection | 0.6075 | 0.4004 | 0.1738 | 0.4870 | 0.6302 | 2.6536 |

Under the sharper teacher at cold start (0 warmup), `intersection` covers the *least* student probability (0.2778) and least teacher probability (0.4459, mean size 1.69 tokens) yet achieves the best cold-start accuracy (0.6631):

| Mask ($\tau = 0.5$, warm 0) | Switch error | Top-1 | Reward | Student mass | Teacher mass | Mask size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| student | 0.8773 | 0.1009 | 0.1055 | 0.6653 | 0.4604 | 4.0000 |
| teacher | 0.8773 | 0.1009 | 0.1055 | 0.4357 | 0.9685 | 4.0000 |
| intersection | 0.8773 | 0.1009 | 0.1055 | 0.2778 | 0.4459 | 1.6888 |

## Why unnormalized truncation leaks at least 63% of probability mass

The 1.0000-error collapse comes directly from the global minimum of the unnormalized truncated loss. For any fixed proper subset $S_k \subsetneq V$, minimizing

```math
\mathcal{L}_k = \sum_{a \in S_k} \pi_\theta(a)\log\frac{\pi_\theta(a)}{\pi_{\text{teacher}}(a)}
```

places zero penalty on probability assigned to excluded tokens $a \notin S_k$. Differentiating with respect to each kept probability $\pi_\theta(a)$ sets $\log(\pi_\theta(a)/\pi_{\text{teacher}}(a)) + 1 = 0$, giving $\pi_\theta(a) = \pi_{\text{teacher}}(a)/e$. Because those kept probabilities sum to at most $1/e$, strictly less than 1, the simplex constraint is inactive. The exact global minimum over all probability distributions is therefore

```math
\pi_\theta^*(a) = \frac{\pi_{\text{teacher}}(a)}{e} \quad (a \in S_k), \qquad \sum_{a \notin S_k} \pi_\theta^*(a) = 1 - \frac{1}{e}\sum_{a \in S_k} \pi_{\text{teacher}}(a)
```

Even if $\pi_\theta$ starts equal to $\pi_{\text{teacher}}$, this loss pushes every kept probability down by a factor of $e$ and dumps at least $1 - 1/e$ (about 63%) of total probability onto excluded tokens.

Evaluating that minimum at both temperatures explains every row in both tables:

- **At $\tau = 1.0$, `<sep>` absorbs the leaked mass.** The teacher puts mean probability 0.466 on the target and 0.8727 across its top 4: distance 0, both distance-1 tokens at weight $e^{-1} \approx 0.368$, and one distance-2 token at weight $e^{-2} \approx 0.135$. That caps the target's minimum probability at $0.466 / e \approx 0.172$ while pushing 68% of mass onto the five excluded tokens. Because `<sep>` has weight 0.02, well below 0.135, it sits outside the teacher's top 4 at every position. Under a fixed `teacher` mask, `<sep>` is never penalized and absorbs leaked mass on every step, driving greedy error to 1.0000. Under `student` top-4, whichever wrong tokens rise into the top 4 rotate back into the loss and get pushed down again, flattening $\pi_\theta$ to uniform (2.1972) instead of collapsing onto `<sep>`.
- **At $\tau = 0.5$, `<sep>` enters the teacher's top 4.** Halving temperature raises the target's mean teacher probability to 0.751 (minimum $0.751 / e \approx 0.276$, more than double the 0.129 average across the five excluded tokens). It also shrinks distance-2 content weights to $e^{-2/0.5} = e^{-4} \approx 0.0183$, below `<sep>`'s weight of 0.02. That single flip pulls `<sep>` *inside* the teacher's top 4 on every label. With no wrong token permanently outside the loss, `teacher` and `intersection` jump from 1.0000 error to 0.64–0.68 at cold start, beating `student` (0.85) because they avoid reinforcing arbitrary early student guesses. Even after 250 warmup steps, full-vocab entropy is still 1.32, so the $\pi_{\text{teacher}}/e$ pull still drains mass out of any $k = 4$ mask and keeps all truncated runs behind full-vocab reverse KL (0.68–0.74 vs 0.27).

This clarifies the exact scope of these four top-k experiments. The 63% probability leak comes specifically from summing *unnormalized* reverse KL over a subset $S_k$ without accounting for $S_k^c$. Production distillation pipelines avoid that minimum by renormalizing over $S_k$, merging excluded mass into a single residual tail bucket (restoring $\sum \nabla \pi_\theta = 0$), or using sampled-token `OPDPG`. Adding a residual tail bucket to `OPDTopKReverseKL` is the direct control test of this diagnosis. Keeping the sum unnormalized here makes the pressure from omitted teacher mass and weak teacher contrast directly visible.

## Reproduction

Broad soft teacher (`teacher_temperature=1.0`, writes `opd_sandbox/analysis/results/soft_teacher_topk.csv` and `soft_teacher_topk.png`):

```bash
python -m opd_sandbox.experiments.soft_teacher_topk \
  --top_ks 4 \
  --supports student,teacher,intersection \
  --warmup_steps 0,100,200,250 \
  --num_steps 300 \
  --eval_every 10 \
  --batch_size 64 \
  --num_seeds 3 \
  --vocab_size 8 \
  --seq_len 8 \
  --teacher_temperature 1.0 \
  --special_token_weight 0.02 \
  --overlap_k 4 \
  --output_dir opd_sandbox/analysis/results
```

Sharper soft teacher: run the same command with `--teacher_temperature 0.5` and `--output_dir opd_sandbox/analysis/results/soft_teacher_topk_temp05`.
