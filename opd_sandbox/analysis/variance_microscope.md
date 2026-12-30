# Gradient variance across sequence lengths (`variance_microscope`)

Before tuning top-k masks, warmup schedules, or teacher temperature, an on-policy distillation objective has to produce gradients whose variance stays bounded as completions get longer. If the estimator drowns in horizon noise on short sequences, downstream tweaks will not fix it.

To isolate estimator variance from optimization dynamics, we freeze a randomly initialized 1-layer causal transformer (`vocab_size=2`, giving 3 output tokens including `<sep>`, matching `variance_microscope.py`'s default). We then evaluate three objectives on identical batches sampled from $\pi_\theta$ on `ReversalTask` across horizons $T = 4, 8, 16, 32, 64$:

| Estimator | Loss definition |
| --- | --- |
| `sequence_pg` | Cumulative-return policy gradient with $R_t = \sum_{u=t}^{T} r_u$, summed across tokens per completion (`.sum(dim=1).mean()`). |
| `token_pg` | One-step ($\gamma = 0$) sampled policy gradient, averaged per token (`.mean()`). |
| `full_vocab_rkl` | Exact per-token $D_{\text{KL}}(\pi_\theta \Vert \pi_{\text{teacher}})$ over all tokens, averaged per token (`.mean()`). |

For each estimator, we project the parameter gradient $g$ onto a fixed random unit-norm vector $u$ and measure the variance of $u^\top g$ across batches. Projecting onto an isotropic unit vector gives an unbiased estimate of average per-coordinate gradient variance $\frac{1}{d}\mathrm{Tr}(\mathrm{Cov}(g))$ without discarding sign cancellations, unlike gradient-norm variance. Because projection variance scales quadratically with loss scale,

```math
\mathrm{Var}\bigl(u^\top (c g)\bigr) = c^2\,\mathrm{Var}(u^\top g)
```

we check the `.sum()` versus `.mean()` normalization factor directly below.

## Horizon scaling

Mean gradient-projection variance across three seeds (60 batches of 16 completions per seed):

| Horizon $T$ | `full_vocab_rkl` | `token_pg` | `sequence_pg` |
| ---: | ---: | ---: | ---: |
| 4 | 1.19e-4 | 5.44e-4 | 4.73e-2 |
| 8 | 5.36e-5 | 2.32e-4 | 2.24e-1 |
| 16 | 2.91e-5 | 1.11e-4 | 1.75e+0 |
| 32 | 1.27e-5 | 5.64e-5 | 1.42e+1 |
| 64 | 6.93e-6 | 2.50e-5 | 8.89e+1 |

Log-log slopes against $T$ and 4-to-64 growth factors:

| Estimator | Log-log slope | Growth (4 to 64) |
| --- | ---: | ---: |
| `full_vocab_rkl` | -1.03 | 0.06x |
| `token_pg` | -1.09 | 0.05x |
| `sequence_pg` | 2.77 | 1882x |

Even at $T = 4$, `sequence_pg` is 398× noisier than exact reverse KL. By $T = 64$, the gap reaches $1.28 \times 10^7$ times. One-step `token_pg` stays within a flat 4–5× factor of exact reverse KL at every horizon.

## Why cumulative returns blow up variance even after matching normalization

Because `sequence_pg` sums across $T$ tokens per completion while `token_pg` and `full_vocab_rkl` average per token, an obvious question is how much of the gap comes from the $T^2$ normalization factor alone. Checking both conventions shows that normalization shifts every curve by $T^2$ without closing the gap between local and cumulative credit:

- **Under per-token averaging (`.mean()`):** `token_pg` and `full_vocab_rkl` average $T$ times as many token observations per batch as $T$ grows, so variance falls as $1/T$ (measured slopes -1.09 and -1.03). Dividing `sequence_pg` by $T$ shifts its variance down by $T^2$, leaving a slope near +0.8. It still *grows* with horizon while both local estimators shrink.
- **Under per-completion summing (`.sum()`):** multiplying `token_pg` and `full_vocab_rkl` by $T$ shifts their variance up by $T^2$ to slope $\approx +1$, still nearly two powers of $T$ cleaner than `sequence_pg`'s 2.77.

The extra $O(T^2)$ blowup comes from summing a nonzero-mean reward. On-policy ($\pi_{\text{old}} = \pi_\theta$), each per-token reverse-KL reward has strictly negative expectation whenever the student differs from the teacher:

```math
r_u = \log \pi_{\text{teacher}}(y_u \mid x, y_{\lt u}) - \log \pi_{\text{old}}(y_u \mid x, y_{\lt u}), \qquad \mathbb{E}[r_u] = -D_{\text{KL}}(\pi_\theta \Vert \pi_{\text{teacher}}) \lt 0
```

Summing forward into the return $R_t = \sum_{u=t}^{T} r_u$ makes the magnitude of $R_t$ grow linearly with remaining length $T - t + 1$, so $\mathbb{E}[R_t^2]$ grows as $O(T^2)$. Summing $T$ score terms weighted by $R_t$ then compounds into cubic variance growth $O(T^3)$, matching the measured slope of 2.77. Summing analytically over the vocabulary (`full_vocab_rkl`) removes token-sampling variance altogether, while keeping credit one-step at $\gamma = 0$ (`token_pg`) pays only a constant 4–5× sampling tax and avoids the horizon blowup.

With per-token credit keeping horizon variance under control, the next step is testing whether restricting exact reverse KL to the student's top-k tokens works from scratch ([`topk_stability.md`](topk_stability.md)).

## Reproduction

Runs from the repository root in about 22 seconds locally, writing `opd_sandbox/analysis/results/variance_microscope.csv` and `variance_microscope.png`:

```bash
python -m opd_sandbox.experiments.variance_microscope \
  --horizons 4,8,16,32,64 \
  --num_batches 60 \
  --batch_size 16 \
  --num_seeds 3 \
  --output_dir opd_sandbox/analysis/results
```
