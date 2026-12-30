# Results matrix

Source tables and readings behind the six `rl_sandbox` sweeps summarized in the [repository README](../../README.md). All runs use three seeds, `batch_size=96`, and the default `token_reversal` transformer unless noted. Table cells report mean (sample SD) across the three seeds; the embedded figures plot mean and standard error via [`plot_evidence.py`](plot_evidence.py). Exact reproduction commands are in [`sweep_manifest.md`](sweep_manifest.md).

## Clean influence baselines (`token_reversal`)

![Clean token-reversal learning curves](figures/influence.png)

```bash
python -m rl_sandbox.train --task token_reversal --batch_size 96 \
  --num_steps 300 --eval_every 20 --num_seeds 3
```

| Method | Extra args | Final `test_error` |
| --- | --- | ---: |
| `DG` | none | 0.3345 (0.0043) |
| `GRPO` | `--group_size 8 --inner_epochs 4` | 0.3536 (0.0106) |
| `TPO` | `--group_size 8 --inner_epochs 4` | 0.2399 (0.0573) |

At matched rollout budget and update count, `TPO` finishes clearly ahead of `GRPO` (0.24 vs 0.35), clearing seed-to-seed spread comfortably. The entropy sweep below rules out premature sharpening as the explanation: `TPO` ends near `DG`'s entropy (0.41 vs 0.47) and never drops below 0.1, whereas `GRPO` collapses past 0.1 around step 53.

Because both methods update on all eight rollouts per prompt group, the gap stems from update geometry rather than sample utilization. `GRPO` applies an independent token-level clipped PPO surrogate scaled by z-scored rewards, relying on hard clipping to cap step size across the four inner epochs. `TPO` forms an anchored exponential-tilting target $q_i \propto p_{\text{old}, i}\exp(\text{skill}_i / \eta)$ on the candidate simplex and minimizes listwise cross-entropy against the current candidate softmax $p$. Its gradient $\sum_i (q_i - p_i)\nabla_\theta \log \pi_\theta(y_i)$ decays smoothly as $p \to q$ within each outer step, delivering sharper error reduction without hammering the policy into collapse.

## False-positive reward noise (`token_reversal`)

![False-positive reward-noise learning curves](figures/reward_noise.png)

```bash
python -m rl_sandbox.train --task token_reversal --batch_size 96 \
  --reward_noise 0.2 --reward_noise_mode false_positive_rare_token \
  --num_steps 300 --eval_every 20 --num_seeds 3
```

| Method | Extra args | Final `test_error` | Final entropy |
| --- | --- | ---: | ---: |
| `DG` | none | 0.3778 (0.0034) | 0.9599 (0.0510) |
| `UncertaintyDG` | none | 0.4013 (0.0286) | 1.0052 (0.0643) |
| `FilteredDG` | default threshold 0.5 | 0.3778 (0.0034) | 0.9599 (0.0510) |
| `FilteredDG` | `--uncertainty_threshold 0.2` | 0.6536 (0.1260) | 1.0322 (0.0297) |
| `FilteredDG` | `--uncertainty_threshold 0.3` | 0.3810 (0.0129) | 0.9883 (0.0647) |
| `RewardVarianceDG` | none | 0.3921 (0.0209) | 0.7879 (0.0360) |
| `ASPO` | none | 0.3708 (0.0095) | 0.1531 (0.0589) |
| `R2VPO` | none | 0.3787 (0.0042) | 0.1811 (0.0428) |

Reading test error without final entropy misses half of what happened. Rare-token false positives target the exact samples that delight-style methods normally amplify, forcing every noise heuristic to trade true-signal retention against false-positive suppression. `UncertaintyDG` and `RewardVarianceDG` stay conservative, preserving entropy close to `DG` (1.01 and 0.79 vs 0.96) while conceding a small error margin (0.40 and 0.39 vs 0.38).

In ungrouped runs, the shared uncertainty proxy falls back to the batch-wide reward standard deviation across all three uncertainty variants. For `FilteredDG`, that granularity mismatch turns a per-sample filter into a binary batch switch: threshold 0.5 passes almost every batch and reproduces `DG` (0.3778), while threshold 0.2 drops almost every batch and starves the optimizer (0.6536 error with 0.1260 SD). That sharp cliff diagnoses the batch-level proxy rather than hard filtering in general.

`ASPO` and `R2VPO` reach the lowest errors (0.37–0.38) while burning entropy down to 0.15 and 0.18. Because this sweep runs strictly on-policy (`delay=0`, `inner_epochs=1`), the importance ratio is identically 1 on every token, leaving both `ASPO`'s ratio flip and `R2VPO`'s ratio-variance penalty dormant. Those two rows therefore function as ungated policy-gradient baselines against gated `DG`, explaining why they track each other closely. Isolating their ratio-handling differences requires off-policy drift (`delay > 0` or `inner_epochs > 1`).

## Dense correction on reward chains (`chain_reversal`)

![Reward-chain dense correction trajectories](figures/dense_correction.png)

```bash
python -m rl_sandbox.train --task chain_reversal --batch_size 96 \
  --eval_every 50 --num_seeds 3
```

At 300 steps, exact-match `test_error` cannot separate methods on `chain_reversal`: even supervised `CE` remains near 0.99 error. Extending the horizon to 1500 steps lets all three methods finish and exposes the convergence ordering.

| Method | Steps | Final `test_error` | First zero-error step |
| --- | ---: | ---: | ---: |
| `CE` | 1500 | 0.0000 (0.0000) | 733.3333 (57.7350) |
| `SelfDistillDG` | 1500 | 0.0000 (0.0000) | 466.6667 (125.8306) |
| `SCOPELite` | 1500 | 0.0000 (0.0000) | 533.3333 (104.0833) |

Both reviser methods hit zero exact-match error 200 to 270 steps before supervised `CE` (467 for `SelfDistillDG`, 533 for `SCOPELite`, 733 for `CE`). Two mechanisms drive that gain, and both attach strict caveats to transferring it. First, both methods supervise from exact task labels: `SelfDistillDG` uses token-level label correctness directly for its DG gate, RL term, and gate-weighted dense CE (bypassing `batch.rewards`), while `SCOPELite` pairs trajectory-reward DG with dense CE on the suffix starting at the first error. Second, both train on actor-generated prefixes rather than teacher-forced ground-truth prefixes (`CE`), reducing exposure bias under greedy decoding. Whether a noisy learned reviser preserves any of this lead over supervised training remains an open empirical question.

## Freshness-aware replay (`token_reversal`, `delay=4`)

![Replay freshness trajectories](figures/replay.png)

```bash
python -m rl_sandbox.train --task token_reversal --batch_size 96 \
  --delay 4 --num_steps 300 --eval_every 20 --num_seeds 3
```

| Method | Replay args | Final `test_error` | Mean replay age |
| --- | --- | ---: | ---: |
| `DG` | none | 0.5032 (0.0080) | n/a |
| `ReplayDG` | `--replay_capacity 5` | 0.5032 (0.0080) | 4.0000 (0.0000) |
| `FreshDG` | `--replay_capacity 5` | 0.4902 (0.0049) | 4.0000 (0.0000) |
| `ReplayDG` | `--replay_capacity 32` | 0.9997 (0.0006) | 18.0667 (9.5237) |
| `FreshDG` | `--replay_capacity 32` | 0.5946 (0.1391) | 16.4667 (7.9418) |
| `FreshDG` | `--replay_capacity 32 --replay_age_decay 0.5` | 0.5048 (0.0082) | 7.4444 (5.5496) |

The six rows split cleanly into two regimes. At `--replay_capacity 5` and `--delay 4`, every eligible batch in the buffer is forced to be exactly 4 steps old, so `FreshDG` has no age distribution to weight across and barely differs from delayed `DG` (0.49 vs 0.50). Raising capacity to 32 decouples capacity from minimum delay and lets mean sample age climb to 16–18 steps. Unweighted `ReplayDG` then averages gradients from obsolete policies and collapses to chance (1.00 error), while default `FreshDG` (`age_decay=0.02`) still degrades badly (0.59 with 0.14 SD). Strengthening age decay to `--replay_age_decay 0.5` pulls mean effective age down to 7.4 steps and restores delayed-`DG` accuracy (0.50). Replay comparisons need the effective age distribution beside buffer capacity because age, not capacity, sets the off-policy bias.

## Partial credit (`masked_reversal`)

![Masked-reversal scored and unscored trajectories](figures/partial_credit.png)

```bash
python -m rl_sandbox.train --task masked_reversal --batch_size 96 \
  --num_steps 300 --eval_every 20 --num_seeds 3
```

Grouped methods add `--group_size 8`; token-candidate methods also add `--inner_epochs 4`.

| Method | Extra args | Scored `test_error` | Unscored `test_error` |
| --- | --- | ---: | ---: |
| `CE` | none | 0.2738 (0.0612) | 0.2793 (0.0087) |
| `DG` | none | 0.3260 (0.0132) | 0.4711 (0.0149) |
| `DGToken` | none | 0.2851 (0.0234) | 0.6286 (0.0392) |
| `TEMPO` | `--group_size 8` | 0.4975 (0.0098) | 0.5018 (0.0049) |
| `TPOToken` | `--group_size 8 --inner_epochs 4` | 0.0000 (0.0000) | 0.4910 (0.0133) |
| `GRPOToken` | `--group_size 8 --inner_epochs 4` | 0.1229 (0.2126) | 0.4525 (0.0560) |

Both error columns are needed to interpret per-token credit honestly. `TPOToken` solves the scored suffix completely (0.00 across all three seeds) while leaving unscored tokens near chance (0.49), showing clean routing of the available reward. `GRPOToken` matches `TPOToken` on two seeds but stalls near 0.37 on the third, producing the large 0.2126 SD ($\approx \sqrt{3} \times 0.1229$). `TEMPO` exits early on all three seeds after 10 consecutive batches without mixed-reward groups, leaving the regime its nonparametric prefix tree assumes.

`DGToken` beats sequence-level `DG` on the scored suffix (0.29 vs 0.33) while worsening unscored positions (0.63 vs 0.47). One nuance qualifies calling that unscored drop pure damage: `masked_reversal` is autoregressive, so unscored prefix tokens still causally condition the scored suffix, and zeroing unscored baselines in `DGToken` removes indirect credit those prefixes might otherwise receive. Across every RL row, the unscored column demonstrates the hard ceiling of $\nabla_\theta \log \pi(a_t \mid s_t)\, A_t$: token-level credit concentrates existing signal where reward speaks, but it cannot create gradient where reward is silent.

## Entropy-collapse diagnostics (`token_reversal`)

![Entropy and accuracy trajectories](figures/entropy.png)

```bash
python -m rl_sandbox.train --task token_reversal --batch_size 96 \
  --entropy_diagnostics true --num_steps 300 --eval_every 20 --num_seeds 3
```

Grouped methods add `--group_size 8 --inner_epochs 4`.

| Method | Extra args | Final `test_error` | Final entropy | First entropy $\le 0.1$ |
| --- | --- | ---: | ---: | ---: |
| `DG` | none | 0.3345 (0.0043) | 0.4695 (0.0243) | n/a |
| `DGEntropyGuard` | none | 0.3358 (0.0064) | 0.4847 (0.0219) | n/a |
| `ASPO` | none | 0.3742 (0.0040) | 0.0174 (0.0020) | 113.3333 (11.5470) |
| `R2VPO` | none | 0.3754 (0.0023) | 0.0244 (0.0087) | 106.6667 (11.5470) |
| `GRPO` | `--group_size 8 --inner_epochs 4` | 0.3536 (0.0106) | 0.0488 (0.0305) | 53.3333 (11.5470) |
| `TPO` | `--group_size 8 --inner_epochs 4` | 0.2399 (0.0573) | 0.4057 (0.0824) | n/a |

| Method | Whole-run `batch_delta_entropy` | Early `batch_delta_entropy` | Whole-run positive-advantage entropy drop |
| --- | ---: | ---: | ---: |
| `DG` | -0.0020 (0.0069) | -0.0041 (0.0096) | 0.0034 (0.0075) |
| `DGEntropyGuard` | -0.0020 (0.0080) | -0.0037 (0.0107) | 0.0027 (0.0069) |
| `ASPO` | -0.0029 (0.0092) | -0.0073 (0.0120) | 0.1067 (0.1761) |
| `R2VPO` | -0.0029 (0.0104) | -0.0067 (0.0141) | 0.0983 (0.1682) |
| `GRPO` | -0.0070 (0.0234) | -0.0090 (0.0263) | 0.0593 (0.0957) |
| `TPO` | 0.0026 (0.0208) | -0.0011 (0.0215) | 0.0049 (0.0187) |

`GRPO` crosses 0.1 entropy earliest (step 53) and exhibits the steepest sustained negative drift (-0.0070 overall, -0.0090 early). `R2VPO` (step 107) and `ASPO` (step 113) also collapse, with large spiky positive-advantage entropy drops (0.10–0.11) concentrated on a small subset of steps; since both run on-policy here (`delay=0`, `inner_epochs=1`, $\rho = 1$), those two rows capture ungated policy gradient collapsing relative to `DG`. `DG` and `TPO` preserve healthy entropy through all 300 steps, and adding a sampled-action probability guard on top of `DG` (`DGEntropyGuard`) shifts final entropy only slightly (0.48 vs 0.47).

In `GRPO`, standardizing group rewards as $A_i = (R_i - \mu)/\sigma$ amplifies minor reward differences whenever most rollouts in a group agree. On the first inner epoch ($\rho = 1$), PPO clipping is inactive, so low-variance groups push disproportionately hard. Across later inner epochs, clipping zeros gradients outside $[1-\epsilon, 1+\epsilon]$ without shrinking the inflated advantages inside that band. Preventing this collapse requires intervening upstream of symmetric ratio clipping, either removing $1/\sigma$ scaling (`DrGRPO`) or decoupling clip bounds (`DAPOLite`), both implemented in `rl_sandbox` for direct follow-up sweeps.
