# Soft-teacher top-k support

The first four OPD runs used a smoothed one-hot oracle teacher: one sharp target token and a flat uniform tail over every wrong token. That clean contrast exposed the support-mismatch failure mode, but it also made `Overlap@4` tie-sensitive (every wrong token shared the exact same probability) and reduced support selection to a binary test of whether the single target token landed inside top-$k$.

Real distillation teachers distribute probability across plausible alternatives. Here we switch to `soft_reversal`, where the teacher peaks on the correct token, decays exponentially over cyclic content-token distance (controlled by `--teacher_temperature`), and leaves a 0.02 background weight on the separator. We also expand the truncated comparison to three unnormalized top-$k$ support rules ($k=4$ out of 9 actions):

- `student`: the student's current top-$k$ tokens.
- `teacher`: the teacher's current top-$k$ tokens.
- `intersection`: tokens present in both top-$k$ sets.

## Reproduction

Broad soft teacher (`teacher_temperature=1.0`, writes `opd_sandbox/analysis/results/soft_teacher_topk.csv` and `opd_sandbox/analysis/results/soft_teacher_topk.png`):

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

Sharper soft teacher: same command with `--teacher_temperature 0.5` and `--output_dir opd_sandbox/analysis/results/soft_teacher_topk_temp05` (writing `soft_teacher_topk.csv` and `soft_teacher_topk.png` inside that directory).

## Broad soft teacher (`teacher_temperature=1.0`)

Step-300 greedy evaluation (mean (sample SD) across three seeds):

| Support | Warmup steps | Final test error | Final entropy |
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

The full-vocabulary row delivers the first finding before any truncation enters: even with exact reverse KL over all 9 actions, the student finishes at 0.5112 error in 300 steps. The teacher's argmax is 100% accurate at every position, yet broadening its probabilities compresses $\log \pi_{\text{teacher}}(a)$ differences across nearby tokens and weakens the directional term in the reverse-KL gradient. Under that diffuse teacher, every $k=4$ variant struggles badly; `student` support collapses back toward uniform (0.69–0.84 error, entropy 2.197), whereas `teacher` and `intersection` support actively collapse to 1.0000 error with lower entropy (1.76–1.86) through 100–200 warmup steps.

## Sharper soft teacher (`teacher_temperature=0.5`)

Step-300 greedy evaluation (mean (sample SD) across three seeds):

| Support | Warmup steps | Final test error | Final entropy |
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

Halving the teacher temperature nearly halves full-vocabulary error (0.2658) and completely inverts the cold-start ranking of the support rules. At 0 warmup, `teacher` (0.6768) and `intersection` (0.6631) now clearly outperform `student` support (0.8471). After 250 warmup steps, the ranking flips back again, with `student` support (0.6773) finishing slightly ahead of both `intersection` (0.7131) and `teacher` (0.7358). None of the $k=4$ variants matches full-vocabulary reverse KL within 300 steps.

## Switch-point diagnostics

Broad teacher at 250 warmup steps (identical pre-switch checkpoint across all three supports):

| Support | Switch error | Top-1 agreement | Reward | Student mass | Teacher mass | Support size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| student | 0.6075 | 0.4004 | 0.1738 | 0.6943 | 0.6782 | 4.0000 |
| teacher | 0.6075 | 0.4004 | 0.1738 | 0.5981 | 0.8727 | 4.0000 |
| intersection | 0.6075 | 0.4004 | 0.1738 | 0.4870 | 0.6302 | 2.6536 |

Sharper teacher at cold start (0 warmup):

| Support | Switch error | Top-1 agreement | Reward | Student mass | Teacher mass | Support size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| student | 0.8773 | 0.1009 | 0.1055 | 0.6653 | 0.4604 | 4.0000 |
| teacher | 0.8773 | 0.1009 | 0.1055 | 0.4357 | 0.9685 | 4.0000 |
| intersection | 0.8773 | 0.1009 | 0.1055 | 0.2778 | 0.4459 | 1.6888 |

Those two switch tables make clear why no single support-mass metric picks the winner. Under the broad teacher at 250 warmup steps, `teacher` support captures the highest teacher probability mass (0.8727) yet finishes worst (0.9173 error). Under the sharper teacher at cold start, `intersection` captures the *lowest* student mass (0.2778) and lowest teacher mass (0.4459, average width 1.69 tokens) yet achieves the strongest cold-start accuracy (0.6631).

## Why unnormalized truncation leaks mass and flips the winning support

The sharpest clue in the tables is `teacher` support hitting 1.0000 error with 1.85 entropy at `teacher_temperature=1.0`. A starved update would stall near random error (0.88) or hold the warmup checkpoint (0.61); reaching 1.0000 error means gradient descent actively drove the student's argmax off the target token onto an excluded action.

The stationary point of the unnormalized truncated objective explains both that collapse and why the winning support flips across regimes. For any fixed proper subset $S_k$ of the vocabulary, minimizing $\mathcal{L}_k = \sum_{a \in S_k} \pi_{\text{student}}(a)\log(\pi_{\text{student}}(a)/\pi_{\text{teacher}}(a))$ places zero penalty on probability mass placed in the excluded complement $S_k^c$. Setting the derivative $\log(\pi_{\text{student}}(a)/\pi_{\text{teacher}}(a)) + 1 = 0$ gives the unconstrained interior minimum

```math
\pi_{\text{student}}^*(a) = \frac{\pi_{\text{teacher}}(a)}{e} \quad (a \in S_k), \qquad \sum_{a \notin S_k} \pi_{\text{student}}^*(a) = 1 - \frac{1}{e}\sum_{a \in S_k} \pi_{\text{teacher}}(a)
```

which actively dumps at least $1 - 1/e \approx 63\%$ of student probability mass into the excluded tail while capping every retained action at $\pi_{\text{teacher}}(a)/e$.

Evaluating that equilibrium at both temperatures explains every row in the tables:

- **Broad teacher (`temperature=1.0`):** The teacher places mean probability 0.466 on the target and 0.8727 across its top 4, capping the target's equilibrium probability at $0.466/e \approx 0.172$ while dumping 68% of mass into the five excluded actions. Because the separator's unnormalized weight (0.02) lies strictly below the teacher's top 4 on every position, it is permanently excluded from `teacher` support and absorbs leaked mass across every step, driving greedy error to 1.0000. Under `student` support, whichever tokens rise into the top 4 rotate into the loss and get pushed back down, flattening the policy to uniform (entropy 2.1972) instead of collapsing onto a permanently shielded wrong token.
- **Sharper teacher (`temperature=0.5`):** Halving temperature raises the target's equilibrium probability to $0.751/e \approx 0.276$ (more than double the 0.129 average across five excluded actions) and drops distance-2 content weights to $e^{-4} \approx 0.0183 < 0.02$, pulling the separator *inside* the teacher's top 4 on every label. With no wrong token permanently shielded from the loss, `teacher` and `intersection` support jump from 1.0000 error to 0.64–0.68 at cold start, outperforming `student` support (0.85) because they avoid reinforcing arbitrary early student modes. Even after 250 warmup steps, however, the student has not driven excluded-tail probability close enough to zero (full-vocab entropy is still 1.32), so the unnormalized interior minimum pulls probability back out of any $k=4$ support and leaves `student` support only slightly ahead (0.68 vs 0.71–0.74).

This completes the picture from the earlier hard-oracle runs. Unnormalized support-truncated OPD requires three conditions simultaneously: a sharp enough teacher contrast, a student already concentrated tightly enough to suppress probability leakage into the excluded tail, and a support rule matched to which of those constraints is currently binding. Neither student mass, teacher mass, nor overlap alone certifies safety.
