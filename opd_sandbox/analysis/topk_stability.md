# Cold-start top-k stability

Once per-token credit keeps horizon variance bounded ([`variance_microscope.md`](variance_microscope.md)), computing reverse KL only on the student's top-k tokens looks like a simple way to save memory and compute. In typical LLM distillation pipelines, $\pi_\theta$ already puts substantial probability on teacher-favored tokens through same-family initialization or prior SFT.

Here we test the opposite limit: a randomly initialized policy trained from scratch on 9-token `reversal`. The task uses `vocab_size=8` content tokens plus `<sep>` over `seq_len=8`, formatted as `[x_1 ... x_8, <sep>, y_1 ... y_8]`. The smoothed one-hot teacher puts probability 0.999 on the true token and $10^{-3} / 8 = 1.25 \times 10^{-4}$ on every wrong token.

The truncated loss sums reverse-KL terms literally over the student's current top-k token set $S_k$ at each prefix state $s$ without renormalizing, writing $a$ for candidate next tokens:

```math
\mathcal{L}_k = \sum_{a \in S_k} \pi_\theta(a \mid s)\,\bigl(\log \pi_\theta(a \mid s) - \log \pi_{\text{teacher}}(a \mid s)\bigr)
```

Setting $k = 9$ recovers exact full-vocabulary reverse KL $D_{\text{KL}}(\pi_\theta \Vert \pi_{\text{teacher}})$. Leaving the sum unnormalized is deliberate so probability mass outside $S_k$ cannot hide behind renormalization.

## Cold-start top-k locks onto uniform entropy

All tables below report `mean (sample SD)` across three seeds. Greedy evaluation runs through step 300, while behavioral diagnostics (`diag_*`) end at step 280 because step 300 runs evaluation only without another training forward pass.

Final greedy evaluation at step 300:

| Variant | Test error | Entropy |
| --- | ---: | ---: |
| `full_vocab_rkl` | 0.0045 (0.0069) | 0.0868 (0.0494) |
| `sampled_pg` | 0.6350 (0.0057) | 1.6018 (0.0297) |
| `topk_rkl_k1` | 0.8619 (0.0065) | 2.1971 (0.0000) |
| `topk_rkl_k2` | 0.8538 (0.0051) | 2.1972 (0.0000) |
| `topk_rkl_k4` | 0.8491 (0.0367) | 2.1972 (0.0000) |

One quirk of `Overlap@4` matters when reading the step-280 table below. Because all 8 wrong tokens share the exact same teacher probability ($1.25 \times 10^{-4}$), 3 of the teacher's 4 "top-4" slots are arbitrary ties. Even a 99.5%-accurate student therefore scores only $(1 + 3 \cdot 3/8)/4 \approx 0.53$. Top-1 agreement, reward, and teacher probability inside $S_k$ are the clean diagnostics here.

Step-280 behavioral diagnostics:

| Variant | Reverse KL | Top-1 agreement | Overlap@4 | Reward |
| --- | ---: | ---: | ---: | ---: |
| `full_vocab_rkl` | 0.7436 (0.6037) | 0.9212 (0.0684) | 0.5301 (0.0270) | 0.8939 (0.0835) |
| `sampled_pg` | 4.9129 (0.0184) | 0.3613 (0.0170) | 0.4899 (0.0398) | 0.2578 (0.0167) |
| `topk_rkl_k1` | 5.7917 (0.0010) | 0.1419 (0.0285) | 0.3913 (0.0020) | 0.1087 (0.0141) |
| `topk_rkl_k2` | 5.7913 (0.0007) | 0.1276 (0.0439) | 0.4365 (0.1227) | 0.1087 (0.0141) |
| `topk_rkl_k4` | 5.7902 (0.0005) | 0.1517 (0.0130) | 0.5145 (0.0384) | 0.1074 (0.0137) |

Captured probability mass on the student's selected top-k set at step 280:

| Variant | Student top-k mass | Teacher mass on student top-k |
| --- | ---: | ---: |
| `topk_rkl_k1` | 0.1130 (0.0003) | 0.1419 (0.0284) |
| `topk_rkl_k2` | 0.2242 (0.0002) | 0.2552 (0.0517) |
| `topk_rkl_k4` | 0.4469 (0.0002) | 0.5299 (0.0417) |

Exact full-vocab reverse KL solves the task cleanly (0.0045 error), and even noisy `sampled_pg` makes real progress (0.6350 error, 0.36 top-1 agreement). Every student-top-k run freezes at entropy 2.1972, which is exact $\ln 9$ to four decimal places. Student top-k probability sits right near the uniform floor $k/9$: 0.113, 0.224, and 0.447 versus exact 0.111, 0.222, and 0.444. Rather than collapsing onto a wrong answer, $\pi_\theta$ stays completely uniform.

## Why unnormalized top-k pushes the student back to uniform

Differentiating the truncated loss with respect to $\theta$, holding the teacher and the discrete mask $S_k$ locally fixed, gives:

```math
\nabla_\theta \mathcal{L}_k = \sum_{a \in S_k} \pi_\theta(a \mid s)\,\bigl(\log \pi_\theta(a \mid s) - \log \pi_{\text{teacher}}(a \mid s) + 1\bigr)\,\nabla_\theta \log \pi_\theta(a \mid s)
```

In full-vocabulary reverse KL ($S_k = V$), the $+1$ term cancels out identically because probabilities across the full vocabulary sum to 1. Dropping tokens outside $S_k$ breaks that cancellation, leaving a nonzero leak into the excluded set $S_k^c = V \setminus S_k$:

```math
\sum_{a \in V} \pi_\theta(a)\nabla_\theta \log \pi_\theta(a) = \sum_{a \in V} \nabla_\theta \pi_\theta(a) = 0, \qquad \sum_{a \in S_k} \nabla_\theta \pi_\theta(a) = -\nabla_\theta \pi_\theta(S_k^c) \neq 0
```

Gradient descent can therefore lower the truncated loss simply by pushing probability out of $S_k$ onto excluded tokens.

Evaluating the bracketed weight near a uniform student ($\pi_\theta(a) \approx 1/9$) shows how lopsided that force is even at $k = 4$, where the top-4 captures 0.53 of teacher probability:

- On any wrong token inside $S_k$, $\log(\pi_\theta / \pi_{\text{teacher}}) + 1 \approx \log(889) + 1 \approx +7.8$, pushing that token down hard.
- On the target token inside $S_k$, $\log(\pi_\theta / \pi_{\text{teacher}}) + 1 \approx \log(1/9) + 1 \approx -1.2$, pulling it up far more weakly.

Whenever the target misses $S_k$, every kept token gets pushed down into the excluded tail. Even when the target lands inside $S_k$ at $k = 4$, three wrong tokens each push down with weight +7.8 against one target pulling up with -1.2. That drains net probability out of $S_k$ and rotates the top-4 mask back to $1/9$. Because the truncated loss falls as $\pi_\theta$ flattens over $S_k$, watching loss alone hides a flat policy.

The natural next check is whether warming up with exact full-vocab reverse KL first gets $\pi_\theta$ past this flat regime. [`topk_cold_start.md`](topk_cold_start.md) tests a 100-step warmup directly.

## Reproduction

Runs from the repository root in about 74 seconds locally, writing `opd_sandbox/analysis/results/topk_stability.csv`, `topk_stability.png`, and per-variant CSVs:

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
