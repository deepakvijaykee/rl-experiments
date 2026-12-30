# Variance microscope

Before tuning top-k truncation, warmup schedules, or teacher temperature, an OPD objective has to supply a gradient whose variance stays manageable as sequences lengthen. If the estimator itself drowns in horizon noise at short sequence lengths, downstream tricks cannot rescue it.

To isolate estimator variance cleanly from learning dynamics, teacher quality, and optimizer adaptivity, we freeze a randomly initialized student transformer and evaluate three OPD-style objectives on the exact same batches of student rollouts from `ReversalTask`:

| Estimator | Loss definition |
| --- | --- |
| `sequence_pg` | Cumulative-return score estimator with $R_t = \sum_{u \ge t} r_u$, summed across tokens per sequence. |
| `token_pg` | One-step ($\gamma = 0$) sampled score estimator, averaged per token. |
| `full_vocab_rkl` | Exact per-token $\mathrm{KL}(\pi_{\text{student}} \Vert \pi_{\text{teacher}})$ over the full vocabulary, averaged per token. |

For every estimator we record the variance across batches of a fixed unit-norm random projection of the parameter gradient. Projection variance separates directional gradient noise from raw gradient scale, making cross-estimator scaling directly comparable as the horizon $T$ grows.

## Reproduction

Run from the repository root (about 22 seconds locally; writes `opd_sandbox/analysis/results/variance_microscope.csv` and `opd_sandbox/analysis/results/variance_microscope.png`):

```bash
python -m opd_sandbox.experiments.variance_microscope \
  --horizons 4,8,16,32,64 \
  --num_batches 60 \
  --batch_size 16 \
  --num_seeds 3 \
  --output_dir opd_sandbox/analysis/results
```

## Horizon scaling

Mean gradient-projection variance across three seeds:

| Horizon | `full_vocab_rkl` | `token_pg` | `sequence_pg` |
| ---: | ---: | ---: | ---: |
| 4 | 1.19e-4 | 5.44e-4 | 4.73e-2 |
| 8 | 5.36e-5 | 2.32e-4 | 2.24e-1 |
| 16 | 2.91e-5 | 1.11e-4 | 1.75e+0 |
| 32 | 1.27e-5 | 5.64e-5 | 1.42e+1 |
| 64 | 6.93e-6 | 2.50e-5 | 8.89e+1 |

Log-log slopes and 4-to-64 growth factors:

| Estimator | Log-log slope | Growth (4 to 64) |
| --- | ---: | ---: |
| `full_vocab_rkl` | -1.03 | 0.06x |
| `token_pg` | -1.09 | 0.05x |
| `sequence_pg` | 2.77 | 1882x |

Even at horizon 4, `sequence_pg` is 398x noisier than exact full-vocabulary reverse KL; by horizon 64 the gap reaches $1.28 \times 10^7\times$. One-step `token_pg` stays within a steady 4–5x factor of exact reverse KL across the entire sweep.

## Why cumulative returns blow up variance

Two distinct effects produce the slopes in the table, and separating them shows that the estimator ordering does not depend on how the loss is normalized.

First, `token_pg` and `full_vocab_rkl` average over all tokens in the batch (`.mean()`), matching the per-token training convention used throughout `opd_sandbox`. Longer horizons therefore contribute more independent token observations per batch, reducing projection variance roughly as $1/T$ (fitted slopes -1.09 and -1.03).

Second, `sequence_pg` sums across positions per sequence (`.sum(dim=1).mean()`) and weights each position's score function $\nabla_\theta \log \pi(a_t \mid s_t)$ by the cumulative future return $R_t = \sum_{u=t}^{T} r_u$. The per-token reverse-KL reward $r_u = \log \pi_{\text{teacher}}(a_u \mid s_u) - \log \pi_{\text{old}}(a_u \mid s_u)$ is not zero-mean: its expectation is $-\mathrm{KL}(\pi_{\text{student}} \Vert \pi_{\text{teacher}})$, strongly negative early in training. The cumulative return $R_t$ therefore grows linearly with remaining length $T - t + 1$, making $\mathbb{E}[R_t^2]$ scale as $O(T^2)$. Summing $T$ score terms each scaled by $R_t$ compounds the two factors into near-cubic variance growth $O(T^3)$ (measured slope 2.77).

Putting all three estimators on identical normalization leaves the qualitative separation intact. Dividing `sequence_pg` by $T$ to match per-token averaging shifts its variance down by $T^2$ (from slope 2.77 to roughly +0.8), so its noise still climbs with horizon while both local estimators fall as $1/T$. Conversely, summing the local estimators over tokens shifts them up by $T^2$ to slope $\approx +1$, still nearly two powers of $T$ cleaner than `sequence_pg`.

`full_vocab_rkl` is the cleanest of the three because summing analytically over the vocabulary eliminates action-sampling variance inside the KL altogether; `token_pg` pays a constant 4–5x sampling penalty while avoiding the cumulative-return pathology. The exact exponents reflect this toy architecture and teacher smoothing, yet the mechanism transfers directly: per-token distillation changes the stability regime of the optimizer before a single step of learning occurs.
