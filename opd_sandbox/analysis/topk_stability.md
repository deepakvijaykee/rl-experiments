# Cold-start top-k stability

Top-k support truncation is widely used in LLM on-policy distillation to cut memory and stabilize training. In typical LLM pipelines, however, the student already shares substantial local support with the teacher through same-family initialization or prior SFT. Here we stress-test the opposite boundary: a randomly initialized student trained from scratch against a smoothed one-hot oracle teacher on `reversal` (`vocab_size=8`, giving 9 action tokens including the separator).

The truncated loss is intentionally literal and unnormalized:

```math
\mathcal{L}_k = \sum_{a \in S_k} \pi_{\text{student}}(a \mid s)\,\bigl(\log \pi_{\text{student}}(a \mid s) - \log \pi_{\text{teacher}}(a \mid s)\bigr)
```

where $S_k$ is the student's current top-$k$ action set. Setting $k$ equal to the vocabulary recovers exact reverse KL. Leaving the sum unnormalized over $S_k$ is deliberate: renormalizing would conceal omitted teacher probability mass from the objective, whereas the failure mode we want to inspect lives inside that omitted mass.

## Reproduction

Run from the repository root (about 74 seconds locally; writes `opd_sandbox/analysis/results/topk_stability.csv`, `opd_sandbox/analysis/results/topk_stability.png`, and per-variant CSVs):

```bash
python -m opd_sandbox.experiments.topk_stability \
  --top_ks 1,2,4 \
  --num_steps 300 \
  --eval_every 20 \
  --batch_size 64 \
  --num_seeds 3 \
  --vocab_size 8 \
  --seq_len 8 \
  --overlap_k 4 \
  --output_dir opd_sandbox/analysis/results
```

## Results

All values are mean (sample SD) across three seeds.

Final greedy evaluation at step 300:

| Variant | Test error | Entropy |
| --- | ---: | ---: |
| `full_vocab_rkl` | 0.0045 (0.0069) | 0.0868 (0.0494) |
| `sampled_pg` | 0.6350 (0.0057) | 1.6018 (0.0297) |
| `topk_rkl_k1` | 0.8619 (0.0065) | 2.1971 (0.0000) |
| `topk_rkl_k2` | 0.8538 (0.0051) | 2.1972 (0.0000) |
| `topk_rkl_k4` | 0.8491 (0.0367) | 2.1972 (0.0000) |

Step-280 behavioral diagnostics:

| Variant | Reverse KL | Top-1 agreement | Overlap@4 | Reward |
| --- | ---: | ---: | ---: | ---: |
| `full_vocab_rkl` | 0.7436 (0.6037) | 0.9212 (0.0684) | 0.5301 (0.0270) | 0.8939 (0.0835) |
| `sampled_pg` | 4.9129 (0.0184) | 0.3613 (0.0170) | 0.4899 (0.0398) | 0.2578 (0.0167) |
| `topk_rkl_k1` | 5.7917 (0.0010) | 0.1419 (0.0285) | 0.3913 (0.0020) | 0.1087 (0.0141) |
| `topk_rkl_k2` | 5.7913 (0.0007) | 0.1276 (0.0439) | 0.4365 (0.1227) | 0.1087 (0.0141) |
| `topk_rkl_k4` | 5.7902 (0.0005) | 0.1517 (0.0130) | 0.5145 (0.0384) | 0.1074 (0.0137) |

Captured probability mass on the student's selected top-$k$ set at step 280:

| Variant | Student top-k mass | Teacher mass on student top-k |
| --- | ---: | ---: |
| `topk_rkl_k1` | 0.1130 (0.0003) | 0.1419 (0.0284) |
| `topk_rkl_k2` | 0.2242 (0.0002) | 0.2552 (0.0517) |
| `topk_rkl_k4` | 0.4469 (0.0002) | 0.5299 (0.0417) |

`Overlap@4` is noisy under a smoothed one-hot teacher because every wrong token has the same tiny probability, so non-target entries depend on tie-breaking. Top-1 agreement, reward, and teacher mass on the retained support provide the reliable behavioral read.

## Why cold-start top-k locks the student onto uniform

Full-vocabulary reverse KL solves the task almost cleanly (0.0045 error), and even noisy `sampled_pg` learns substantially (0.6350 error, 0.36 top-1 agreement). Every student-top-$k$ run fails completely, pinning entropy at 2.1972, which is $\log 9$ to four decimal places: a completely uniform policy over the nine actions. Rather than collapsing onto a wrong mode, the policy refuses to break symmetry at all.

Differentiating $\mathcal{L}_k$ with respect to student parameters $\theta$ (with fixed teacher, so $\nabla_\theta \log \pi_{\text{teacher}} = 0$, treating the discrete mask $S_k$ as fixed) reveals why this happens even at $k=4$, where the top-4 captures 0.53 of teacher mass:

```math
\nabla_\theta \mathcal{L}_k = \sum_{a \in S_k} \pi_{\text{student}}(a \mid s)\,\bigl(\log \pi_{\text{student}}(a \mid s) - \log \pi_{\text{teacher}}(a \mid s) + 1\bigr)\,\nabla_\theta \log \pi_{\text{student}}(a \mid s)
```

Evaluate the bracketed weight near a uniform student ($\pi_{\text{student}}(a) \approx 1/9$) against our smoothed oracle ($\pi_{\text{teacher}} = 0.999$ on the target, $10^{-3}/8 = 1.25 \times 10^{-4}$ on every wrong token):

- On any wrong token inside $S_k$, $\log \pi_{\text{student}} - \log \pi_{\text{teacher}} + 1 \approx \log(889) + 1 \approx +7.8$, creating a strong downward push.
- On the target token (when it happens to land inside $S_k$), $\log \pi_{\text{student}} - \log \pi_{\text{teacher}} + 1 \approx \log(1/9) + 1 \approx -1.2$, a much weaker upward pull.

Two consequences follow immediately. First, whenever the target lies outside $S_k$, every retained token gets pushed down hard, leaking probability out to the $V - k$ excluded tokens and dragging the top-$k$ right back toward $1/9$. Second, even at $k=4$ on positions where the target *is* included, three retained wrong tokens each push downward with weight $+7.8$ against one target pulling upward with weight $-1.2$, still leaking net probability into the excluded tail and rotating the top-4 mask. Meanwhile, the unnormalized loss $\mathcal{L}_k$ can shrink simply by lowering $\pi_{\text{student}}(a)$ over $S_k$ toward uniformity, so a loss-only monitor sees apparent progress while the policy stays completely flat.

This is the toy counterpart of the support-overlap assumption in LLM OPD. Student-top-$k$ truncation works as an efficiency and stability tool once the student already concentrates mass on teacher-favored tokens; applied from an unaligned cold start, it destroys the very symmetry-breaking signal needed to reach that regime.
