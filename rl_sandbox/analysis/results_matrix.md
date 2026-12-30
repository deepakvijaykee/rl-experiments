# Results matrix

Complete tables and analysis for the six `rl_sandbox` sweeps summarized in the [repository README](../../README.md). Exact reproduction commands live in [`sweep_manifest.md`](sweep_manifest.md), and per-method scope notes live in [`implementation_scope.md`](implementation_scope.md).

## How to read these tables

Unless noted otherwise, every run trains a two-layer causal transformer (`d_model=64`, `nhead=2`, `num_layers=2`) across three seeds at `batch_size=96` on `token_reversal`. The vocabulary has `vocab_size=2` content bits plus `<sep>` (3 output tokens), `seq_len=10`, and fractional per-token reward. Keep three reference points in mind:

- **Error scale on `token_reversal` and `masked_reversal`:** uniform guessing over all 3 tokens gives 0.67 error. Avoiding `<sep>` and guessing randomly among `0` and `1` gives 0.50 error. An error of 1.00 means 0% accuracy, collapsing onto wrong tokens. On `chain_reversal`, `test_error` is full-sequence exact-match error.
- **Entropy scale:** maximum entropy over 3 tokens is $\ln 3 \approx 1.10$. Uniform guessing over the two content bits is $\ln 2 \approx 0.69$.
- **Update counts and uncertainty:** final-step table cells report `mean (sample SD)` across the three seeds. Whole-run diagnostic columns, namely `Mean replay age` and the entropy-delta table, report SD pooled across all logged `(step, seed)` rows. Figures plot mean with standard-error bands via [`plot_evidence.py`](plot_evidence.py). One logged step runs `--inner_epochs` Adam updates, so `inner_epochs=4` takes four times as many optimizer updates per step as `inner_epochs=1`.

## 1. Clean on-policy comparison (`token_reversal`)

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

`TPO` drops fastest early, reaching 0.39 error at step 20 versus 0.50 for `DG` and 0.47 for `GRPO`. All three hover near 0.33–0.36 between steps 100 and 200. After step 200, `TPO` pulls away again down to 0.24 while `GRPO` (0.35) and `DG` (0.33) stay flat.

Both `TPO` and `GRPO` sample the same $G = 8$ completions per prompt, run 4 inner epochs per step, and compute the same group-standardized advantage:

```math
A_i = \frac{r_i - \mu}{\sigma}
```

Rollout budget therefore does not explain the gap. The difference is how each method turns $A_i$ into parameter updates across inner epochs.

`GRPO` plugs $A_i$ straight into a token-level clipped policy gradient objective with its default `--grpo_beta 0.04` KL penalty toward $\pi_{\text{old}}$. `TPO` instead forms a soft target distribution $q$ over the $G$ sampled completions and fits the current candidate distribution $p$ to it by cross-entropy:

```math
q_i = \frac{\pi_{\text{old}}(y_i \mid x)\exp(A_i / \eta)}{\sum_{j=1}^G \pi_{\text{old}}(y_j \mid x)\exp(A_j / \eta)}, \qquad p_i = \frac{\pi_\theta(y_i \mid x)}{\sum_{j=1}^G \pi_\theta(y_j \mid x)}
```

```math
\mathcal{L}_{\text{TPO}}(\theta) = -\sum_{i=1}^G q_i \log p_i, \qquad -\nabla_\theta \mathcal{L}_{\text{TPO}}(\theta) = \sum_{i=1}^G (q_i - p_i)\nabla_\theta \log \pi_\theta(y_i \mid x), \qquad \sum_{i=1}^G |q_i - p_i| \le 2
```

Every completion weight $q_i - p_i$ stays bounded inside $[-1, 1]$ and decays smoothly to zero as $p$ approaches $q$. That self-damping lets `TPO` keep improving late in training without collapsing entropy. Both methods ran at default hyperparameters (`lr=1e-3`, `tpo_eta=1.0`, `grpo_beta=0.04` against $\pi_{\text{old}}$ rather than a frozen $\pi_{\text{ref}}$) without per-method tuning.

## 2. Entropy collapse (`token_reversal`)

![Entropy and accuracy trajectories](figures/entropy.png)

```bash
python -m rl_sandbox.train --task token_reversal --batch_size 96 \
  --entropy_diagnostics true --num_steps 300 --eval_every 20 --num_seeds 3
```

Grouped methods add `--group_size 8 --inner_epochs 4`. In the second table below, means and SDs are pooled across all logged `(step, seed)` rows rather than across 3 seed means.

`batch_delta_entropy` is $H_{\text{after}} - H_{\text{before}}$, so negative values mean entropy fell across the update. For `GRPO` and `TPO`, this delta spans all 4 inner epochs of a step, whereas for ungrouped methods it spans 1 inner epoch. `positive-advantage entropy drop` is $-(H_{\text{after}} - H_{\text{before}})$ restricted to tokens with positive `reward - actor_baseline`, so positive values mean collapse. Note that `compute_entropy_diagnostics` uses `reward - actor_baseline` for every method, including `GRPO` and `TPO`.

| Method | Extra args | Final `test_error` | Final entropy | First entropy $\le 0.1$ |
| --- | --- | ---: | ---: | ---: |
| `DG` | none | 0.3345 (0.0043) | 0.4695 (0.0243) | n/a |
| `DGEntropyGuard` | none | 0.3358 (0.0064) | 0.4847 (0.0219) | n/a |
| `ASPO` | none | 0.3742 (0.0040) | 0.0174 (0.0020) | 113.3333 (11.5470) |
| `R2VPO` | none | 0.3754 (0.0023) | 0.0244 (0.0087) | 106.6667 (11.5470) |
| `GRPO` | `--group_size 8 --inner_epochs 4` | 0.3536 (0.0106) | 0.0488 (0.0305) | 53.3333 (11.5470) |
| `TPO` | `--group_size 8 --inner_epochs 4` | 0.2399 (0.0573) | 0.4057 (0.0824) | n/a |

| Method | Whole-run `batch_delta_entropy` | Whole-run positive-advantage entropy drop |
| --- | ---: | ---: |
| `DG` | -0.0020 (0.0069) | 0.0034 (0.0075) |
| `DGEntropyGuard` | -0.0020 (0.0080) | 0.0027 (0.0069) |
| `ASPO` | -0.0029 (0.0092) | 0.1067 (0.1761) |
| `R2VPO` | -0.0029 (0.0104) | 0.0983 (0.1682) |
| `GRPO` | -0.0070 (0.0234) | 0.0593 (0.0957) |
| `TPO` | 0.0026 (0.0208) | 0.0049 (0.0187) |

Read the grouped and ungrouped rows separately first. Within the matched `group_size=8, inner_epochs=4` pair, `GRPO` drops from 1.04 entropy to 0.40 by step 20, crosses 0.1 at step 53 (-0.0070 mean four-epoch delta), and ends at 0.05 well before the task is solved (test error 0.44–0.47). `TPO` holds 0.41 entropy across all 300 steps (+0.0026 mean delta).

Because Adam is nearly invariant to uniform gradient scaling, dividing by $\sigma$ ($\approx 0.14$ at initialization on fractional 10-bit rewards) does not simply make every step 7× larger. Instead, it weights low-variance prompt groups upward relative to high-variance groups and shrinks the effective KL weight `--grpo_beta 0.04` relative to the clipped surrogate by roughly $\sigma$, pulling it near 0.006. Moreover, the KL term pulls toward $\pi_{\text{old}}$ rather than a frozen $\pi_{\text{ref}}$, so its gradient vanishes on epoch 1 and slides with the policy across steps.

`TPO` uses the exact same $1/\sigma$ z-scores without collapsing because its target weights $q_i - p_i$ remain bounded in $[-1, 1]$ and vanish as $p \to q$. `DrGRPO` and `DAPOLite` are implemented in `rl_sandbox` to test removing $1/\sigma$ directly.

Within the `inner_epochs=1` rows, `DG` (0.47) and `DGEntropyGuard` (0.48) keep entropy healthy, with the extra probability guard adding almost nothing on top of `DG`. `ASPO` and `R2VPO` both collapse past 0.1 around steps 107–113, driven by spiky positive-advantage drops (0.10–0.11). Because these runs are strictly on-policy (`delay=0`, `inner_epochs=1`), $\rho_t = 1$ on every token and both act here as plain policy gradient controls. Tiny fp32 logit differences (`~1e-6`) between step-by-step sampling and the full-sequence forward pass occasionally flip a draw over 300 steps, causing the `~0.001–0.01` gap between them. Isolating their ratio rules requires `delay > 0` or `inner_epochs > 1`.

Notice also that `GRPO`'s step 53 corresponds to 212 Adam updates (4 inner epochs per step), compared with 107–113 Adam updates for `ASPO` and `R2VPO`. Per optimizer update, plain PG actually loses entropy faster than `GRPO`. The sharp verified contrast in this sweep is therefore linear policy gradient (`GRPO` and plain PG) versus self-damping updates (`TPO` and `DG`).

## 3. Age-weighted replay (`token_reversal`, `delay=4`)

![Replay trajectories under actor lag](figures/replay.png)

```bash
python -m rl_sandbox.train --task token_reversal --batch_size 96 \
  --delay 4 --num_steps 300 --eval_every 20 --num_seeds 3
```

| Method | Replay args | Final `test_error` | Mean replay age (pooled SD) |
| --- | --- | ---: | ---: |
| `DG` | none | 0.5032 (0.0080) | n/a |
| `ReplayDG` | `--replay_capacity 5` | 0.5032 (0.0080) | 4.0000 (0.0000) |
| `FreshDG` | `--replay_capacity 5` | 0.4902 (0.0049) | 4.0000 (0.0000) |
| `ReplayDG` | `--replay_capacity 32` | 0.9997 (0.0006) | 18.0667 (9.5237) |
| `FreshDG` | `--replay_capacity 32` | 0.5946 (0.1391) | 16.4667 (7.9418) |
| `FreshDG` | `--replay_capacity 32 --replay_age_decay 0.5` | 0.5048 (0.0082) | 7.4444 (5.5496) |

> **Table and figure note:** `Mean replay age` reports the mean and SD pooled across all logged `(step, seed)` rows, reflecting step-to-step age variation across the buffer rather than seed-to-seed disagreement. The figure starts at step 4 and 0.50 error after four fresh warmup steps fill the `delay=4` queue and eliminate `<sep>`. `ReplayDG cap5` overlaps `DG delay4` identically and is omitted from the plot. `FreshDG decay0.5` corresponds to `--replay_capacity 32 --replay_age_decay 0.5`.

Even without replay, a 4-step off-policy lag (`delay=4`) pushes `DG` from 0.33 down to 0.50 error (random bit guessing) with transient spikes before recovery. At `--replay_capacity 5`, every batch old enough to satisfy `min_age = delay = 4` has age 4 exactly. With no spread in sample age, both `ReplayDG` (0.50) and `FreshDG` (0.49) match delayed `DG`.

Raising capacity to 32 lets mean sample age climb to 16–18 steps. Both `ReplayDG` and `FreshDG` draw batches using the trainer's default `fresh_delight` priority (`--replay_age_decay 0.02`), but `ReplayDG` omits any age multiplier in the loss. Averaging updates from obsolete policies drives `ReplayDG` to 0.9997 error, total collapse onto wrong tokens with 0% accuracy.

Default `FreshDG` damps stale losses with `age_decay=0.02` and still degrades to 0.59 (SD 0.14). Raising `--replay_age_decay` to 0.5 both sharpens sampling preference toward newer batches (cutting mean replay age from 16.5 to 7.4 steps) and shrinks stale gradient weights in the loss, recovering delayed-`DG` error (0.50). Buffer capacity alone does not tell you whether a replay run is safe. The sampled age distribution has to be logged beside it.

## 4. False-positive reward noise (`token_reversal`)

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
| `FilteredDG` | default threshold `0.5` | 0.3778 (0.0034) | 0.9599 (0.0510) |
| `FilteredDG` | `--uncertainty_threshold 0.2` | 0.6536 (0.1260) | 1.0322 (0.0297) |
| `FilteredDG` | `--uncertainty_threshold 0.3` | 0.3810 (0.0129) | 0.9883 (0.0647) |
| `RewardVarianceDG` | none | 0.3921 (0.0209) | 0.7879 (0.0360) |
| `ASPO` | none | 0.3708 (0.0095) | 0.1531 (0.0589) |
| `R2VPO` | none | 0.3787 (0.0042) | 0.1811 (0.0428) |

Here `false_positive_rare_token` assigns a fake reward of 1 to 20% of wrong completions that contain `<sep>`, directly targeting the rare wins that `DG` normally amplifies. `UncertaintyDG` and `RewardVarianceDG` stay conservative, keeping entropy near `DG` (1.01 and 0.79 vs 0.96) while giving up 0.01–0.02 in test error (0.40 and 0.39 vs 0.38). As in the entropy sweep, `ASPO` and `R2VPO` run on-policy (`delay=0`, `inner_epochs=1`) as plain policy gradient controls. They finish slightly lower in error (0.37–0.38) while draining entropy down to 0.15–0.18.

`FilteredDG` is omitted from the figure so the curves stay readable, and it shows how sensitive hard filtering is to the granularity of the noise estimate. Because these runs are ungrouped, $\sigma$ falls back to the batch-wide reward standard deviation. For any rewards in $[0, 1]$, Popoviciu's inequality forces $\sigma \le 0.5$. Threshold 0.5 is therefore a strict no-op that passes 100% of batches and reproduces `DG` identically (0.3778 error, 0.9599 entropy). Threshold 0.3 passes most batches (0.3810), while threshold 0.2 turns the filter into a batch-wide shutoff switch and pushes error to 0.6536 (SD 0.1260).

## 5. Partially scored sequences (`masked_reversal`)

![Masked-reversal scored and unscored trajectories](figures/partial_credit.png)

```bash
python -m rl_sandbox.train --task masked_reversal --batch_size 96 \
  --num_steps 300 --eval_every 20 --num_seeds 3
```

Reward scores only the last 5 of 10 output tokens. Grouped methods add `--group_size 8`, and token-candidate methods also add `--inner_epochs 4`.

| Method | Extra args | Scored `test_error` | Unscored `test_error` |
| --- | --- | ---: | ---: |
| `CE` | none | 0.2738 (0.0612) | 0.2793 (0.0087) |
| `DG` | none | 0.3260 (0.0132) | 0.4711 (0.0149) |
| `DGToken` | none | 0.2851 (0.0234) | 0.6286 (0.0392) |
| `TEMPO` | `--group_size 8` | 0.4975 (0.0098) | 0.5018 (0.0049) |
| `TPOToken` | `--group_size 8 --inner_epochs 4` | 0.0000 (0.0000) | 0.4910 (0.0133) |
| `GRPOToken` | `--group_size 8 --inner_epochs 4` | 0.1229 (0.2126) | 0.4525 (0.0560) |

`TPOToken` drives scored error to 0.00 by step 80 across all three seeds while leaving unscored tokens at 0.49, random bit guessing. `GRPOToken` hits 0.00 on two seeds and stalls near 0.37 on the third (SD 0.2126).

Do not read `TPOToken` (0.00) versus `CE` (0.27) as an apples-to-apples sample-efficiency win. `sample_token_candidates` does not divide `batch_size` by `group_size`, so each step evaluates $96 \times 10 \times 8$ next-token candidates against exact per-token labels. On a 3-token vocabulary, 8 draws almost always include the true token. `TPOToken` also runs 4 inner epochs (1,200 Adam updates versus 300 for `CE`) and concentrates all reward signal on the 5 scored positions while `CE` trains all 10. Even with that dense supervision on the suffix, unscored candidate rewards are identically 0, so the unscored column stays flat at 0.49. Token-level credit cannot learn positions where reward gives no feedback.

`DGToken` improves scored error over sequence-level `DG` (0.29 vs 0.33) while hurting unscored positions (0.63 vs 0.47). The cause is a concrete quirk in `DGTokenCreditLoss`. At unscored prefix positions, return-to-go still averages future scored suffix correctness ($\ge 0$), while the baseline is multiplied by `score_mask` and zeroed out. That leaves a strictly non-negative, uncentered advantage (`advantage = +rtg`) on every prefix token, reinforcing whatever wrong tokens (including `<sep>`) the policy emitted whenever the suffix earned reward. `TEMPO` (omitted from the figure) exits early on all three seeds after 10 consecutive batches lose within-group reward variance, halting near 0.50 on both halves.

## 6. Supervised correction on sparse chains (`chain_reversal`)

![Reward-chain dense correction trajectories](figures/dense_correction.png)

```bash
python -m rl_sandbox.train --task chain_reversal --batch_size 96 \
  --eval_every 50 --num_seeds 3
```

At 300 steps, exact-match `test_error` separates nothing on `chain_reversal` because even supervised `CE` remains near 0.99. Extending to 1500 steps lets all three methods converge and separates their timing cleanly.

| Method | Steps | Final `test_error` | First zero-error step |
| --- | ---: | ---: | ---: |
| `CE` | 1500 | 0.0000 (0.0000) | 733.3333 (57.7350) |
| `SelfDistillDG` | 1500 | 0.0000 (0.0000) | 466.6667 (125.8306) |
| `SCOPELite` | 1500 | 0.0000 (0.0000) | 533.3333 (104.0833) |

Both correction methods reach zero exact-match error 200 to 270 steps before supervised `CE`: step 467 for `SelfDistillDG` and step 533 for `SCOPELite`, versus step 733 for `CE`. That speedup rests on two oracle-specific advantages that do not carry over automatically to real deployments.

First, both methods use exact task labels as an error-free corrector. `SelfDistillDG` computes its token-level `DG` advantage, gate, and gate-weighted cross-entropy straight from ground-truth labels, ignoring trajectory rewards. `SCOPELite` keeps trajectory-reward `DG` and adds cross-entropy on the suffix starting at the first wrong token. Second, both train on model-generated prefixes while supervised `CE` teacher-forces on ground-truth prefixes, which cuts exposure bias under greedy decoding. Whether any of this speedup survives once exact labels are replaced by a fallible learned teacher is the question explored in [`opd_sandbox/`](../../opd_sandbox/).
