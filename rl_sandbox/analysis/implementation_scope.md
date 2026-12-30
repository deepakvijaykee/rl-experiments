# Implementation scope

Every method in `rl_sandbox` keeps the core update rule, advantage formula, and normalization of its published paper while omitting distributed rollout workers, learned critics, and serving stacks. Whenever a run violates an algorithm's mathematical assumptions, the trainer raises an error rather than silently estimating a different objective.

The tables below distinguish **toy-setup simplifications** (such as fixed-length sequences removing length-bias effects) from **required assumptions** like binary rewards or mixed prompt groups. Across all grouped methods, `sample_batch` filters out prompt groups with zero reward variance, and the trainer exits early after 10 consecutive batches produce no mixed-reward groups.

## Reference baselines

| Method | Implementation details and limits |
| --- | --- |
| `CE` | Supervised cross-entropy against true labels, ignoring RL rollouts. Exact supervised ceiling on `mnist`. On sequence tasks it teacher-forces on ground-truth prefixes, serving as a dense supervised ceiling rather than an on-policy RL comparator. |
| `REINFORCE` | Uncorrected policy gradient using stale rollouts as sampled. Baseline floor for measuring off-policy corrections. |
| `PG` | Per-token importance-weighted policy gradient, capped at `iw_cap`. Exact on one-step bandits. On sequences, per-token ratios approximate rather than replace full trajectory ratios. |
| `TrajPG` | Trajectory-level importance weighting using the product of per-token ratios before capping. Exact off-policy correction on short sequences (`seq_len <= 10`). Identical to `PG` on one-step bandits. |

## RLVR family

| Method | Implementation details and limits |
| --- | --- |
| `GRPO` | Group-standardized advantages $A_i = (r_i - \mu)/\sigma$, clipped token-level objective, and a reverse-KL penalty (`--grpo_beta`, default 0.04) against the old batch policy $\pi_{\text{old}}$. Omits learned critics and distributed rollout workers. |
| `DrGRPO` | Group-centered advantages without $1/\sigma$ normalization, with response-summed token loss and optional `--grpo_beta` KL penalty. Because toy sequences have fixed length, this isolates removing $1/\sigma$ scaling rather than variable-length bias. |
| `DAPOLite` | Asymmetric clip bounds (`--clip_low`, `--clip_high`), zero-variance group filtering from the grouped sampler, token-level clipping, and no KL penalty (`kl_weight=0` enforced). Omits overlong-response shaping because sequence lengths are fixed. `DAPO` is accepted as an alias. |

## Soft-target methods

| Method | Implementation details and limits |
| --- | --- |
| `TPO` | Anchored target policy optimization over grouped completions. Forms soft target $q_i \propto \pi_{\text{old}}(y_i \mid x)\exp(A_i/\eta)$ from group-standardized rewards $A_i$ (`skill` in code), then minimizes cross-entropy $-\sum_i q_i \log p_i$ against the candidate-softmax distribution $p_i \propto \pi_\theta(y_i \mid x)$. |
| `TPONoAnchor` | Drops the $\pi_{\text{old}}$ anchor so $q_i \propto \exp(A_i/\eta)$, isolating the effect of anchoring. |
| `GroupPG` | Scalar-weighted grouped policy gradient using `TPO`'s standardized $A_i$ without the soft-target cross-entropy objective. |
| `TPOFullAction` | Single-sample full-action classification `TPO`, restricted to on-policy `mnist` (`delay=0`, `replay_capacity=0`, `inner_epochs=1`, clean rewards) so detached current logits act as $\pi_{\text{old}}$. |
| `TPOToken` / `GRPOToken` | Per-prefix token-candidate versions of `TPO` and `GRPO` for dense token-reward tasks (`token_reversal`, `masked_reversal`). Evaluates `batch_size × seq_len × group_size` candidates per step (without dividing `batch_size` by `group_size`) against exact per-token rewards. Requires `delay=0`, `replay_capacity=0`, and clean non-binary rewards. |

## Surprise gating and ratio handling

| Method | Implementation details and limits |
| --- | --- |
| `DG` | Delightful Policy Gradient. Scales advantages by a sigmoid gate of advantage times token surprisal divided by $\eta$. Faithful to the published update. |
| `Kondo` | Pre-screens samples before the learner forward pass using $\pi_{\text{old}}$ log-probs. Binary-searches threshold $\lambda$ to hit `--kondo_keep` and samples $\mathrm{Bernoulli}(\mathrm{sigmoid}((\text{delight} - \lambda)/\eta))$ using max delight per sequence. Wall-clock savings are tiny on small models, so this tests update behavior. |
| `DGToken` | Per-token return-to-go credit: token $t$ receives the fraction of remaining tokens answered correctly. Under `score_mask`, only scored positions enter the return-to-go numerator and denominator, while the baseline is masked to 0 at unscored positions. Unscored prefix positions therefore still receive a non-negative, uncentered return-to-go from the future scored suffix (`advantage = +rtg`). |
| `ASPO` | Inverts the importance ratio ($\pi_{\text{old}}/\pi_\theta$) on positive-advantage tokens and keeps $\pi_\theta/\pi_{\text{old}}$ on negative ones, with one-sided asymmetric clipping. Reduces to ungated `REINFORCE` whenever `delay=0` and `inner_epochs=1` ($\rho_t = 1$ identically). |
| `R2VPO` | Replaces hard ratio clipping with a quadratic ratio-variance penalty (`effective = ratio * (A - 2 * lam * (ratio - 1))`, where `lam` comes from `--eta`, default 1.0) and no hard ratio cap. Reduces to ungated `REINFORCE` whenever `delay=0` and `inner_epochs=1` ($\rho_t = 1$ identically). |
| `DGEntropyGuard` | Wraps ungrouped `DG` and downweights positive-advantage updates when the sampled token's current probability exceeds uniform probability $1/V$. Kept downstream of advantage computation as a local entropy-guard control. |

## Prefix trees and mirror descent

| Method | Implementation details and limits |
| --- | --- |
| `TEMPO` | Prefix-tree credit within grouped completions, adding a branch-gated TD term to the `GRPO` advantage so non-branching tokens reduce to `GRPO`. **Requires:** grouped rollouts with mixed rewards. Once groups lose reward variance, prefix values flatten and the trainer exits early after 10 fallback batches. |
| `MaxRL` | Divides centered rewards by the group mean rather than standard deviation. **Requires:** clean binary rewards (0 or 1) with grouped rollouts. Outside binary rewards the maximum-likelihood equivalence breaks down. |
| `LogGrowth` | Inverse-propensity weighting on exact-match successes. **Requires:** clean binary one-step bandits (`kl_weight=0`) where success reveals the true label. |
| `PMDMean` | Policy mirror descent regressing trajectory-level log-ratios toward context-centered reward (`tau` set by `--eta`, default 1.0). Uses exact $\mathbb{E}[r \mid x]$ when exposed by the task and falls back to the batch mean otherwise. |

## Replay, noisy rewards, and supervised correction

| Method | Implementation details and limits |
| --- | --- |
| `ReplayDG` / `FreshDG` | In-process batch replay buffer using `--replay_priority` (default `fresh_delight` with `--replay_age_decay 0.02`). `ReplayDG` uses plain `DG` loss, while `FreshDG` also multiplies the loss by $\exp(-\text{age decay} \cdot \text{age})$. Built as freshness diagnostics rather than a production replay store. |
| `UncertaintyDG` / `FilteredDG` / `RewardVarianceDG` | All three use reward standard deviation $\sigma$ instead of a learned verifier-confidence model: within-group reward std when grouped, falling back to batch-wide reward std when ungrouped. Because rewards lie in $[0, 1]$, batch $\sigma$ never exceeds 0.5, making `FilteredDG` at threshold 0.5 an exact no-op and lower thresholds a batch-level on/off switch in ungrouped sweeps. |
| `SelfDistillDG` / `SCOPELite` | Toy supervised-correction methods on model-generated prefixes. `SelfDistillDG` computes its token-level `DG` advantage, gate, and gate-weighted cross-entropy directly from exact task labels, bypassing trajectory rewards. `SCOPELite` keeps trajectory-reward `DG` and adds cross-entropy on the suffix starting at the first wrong token of failed completions. Because both use error-free labels, speedups here do not directly predict learned-teacher performance. |
