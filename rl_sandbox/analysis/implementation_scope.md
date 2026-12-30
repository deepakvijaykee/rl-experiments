# Implementation scope

Every method in `rl_sandbox` keeps the published update rule, credit scheme, and normalization choices while dropping distributed rollout infrastructure, learned critics, and large-scale serving machinery. Whenever a configuration violates an estimator's mathematical preconditions, the trainer raises an error rather than silently estimating a different objective.

The tables below distinguish **scoping simplifications** (for example, fixed-length toy sequences removing length-bias effects) from **validity regimes** where the underlying derivation requires a specific task property such as binary rewards or mixed grouped rollouts. Across all grouped methods, `sample_batch` filters out zero-variance prompt groups, and the trainer stops early after 10 consecutive batches with no mixed-reward groups.

## Reference baselines

| Method | Implementation details and limits |
| --- | --- |
| `CE` | Supervised cross-entropy against true labels, ignoring RL rollouts. Exact supervised oracle on `mnist`; on sequence tasks it teacher-forces on ground-truth prefixes (`compute_logits_oracle`), acting as a dense per-token upper bound rather than a like-for-like RL comparator. |
| `REINFORCE` | Uncorrected score-function update using stale actions as sampled. Baseline floor for measuring what off-policy corrections buy. |
| `PG` | Per-token importance-weighted policy gradient (capped at `iw_cap`). Exact on one-step bandits; on sequences, per-token ratios are a standard approximation rather than exact trajectory correction. |
| `TrajPG` | Trajectory-level importance weighting using the full product of per-token ratios (before capping). Exact off-policy correction on short sequences (`seq_len <= 10`); identical to `PG` on one-step bandits. |

## RLVR family

| Method | Implementation details and limits |
| --- | --- |
| `GRPO` | Group-standardized advantages, PPO-style clipped token surrogate, and optional reverse-KL penalty (`--grpo_beta`). Omits learned critics and distributed rollout workers. |
| `DrGRPO` | Group-centered advantages without reward-std normalization, with response-summed token loss. Because toy tasks have fixed response length, this isolates removing $1/\sigma$ scaling rather than variable-length bias. |
| `DAPOLite` | Asymmetric clip bounds (`--clip_low`, `--clip_high`), zero-variance group filtering from the grouped sampler, token-level clipping, and no KL penalty (`kl_weight=0` enforced). Omits overlong-response shaping because sequence lengths are fixed. `DAPO` is accepted as an alias. |

## Candidate-target family

| Method | Implementation details and limits |
| --- | --- |
| `TPO` | Anchored target policy optimization over grouped sampled rollouts: builds $q_i \propto p_{\text{old}, i}\exp(\text{skill}_i/\eta)$ with $p_{\text{old}} = \mathrm{softmax}(\log \pi_{\text{old}}(y))$ and z-scored group rewards, then minimizes cross-entropy over the candidate simplex. |
| `TPONoAnchor` | Drops the $\pi_{\text{old}}$ anchor so $q_i \propto \exp(\text{skill}_i/\eta)$, isolating the effect of anchoring. |
| `GroupPG` | Scalar-weighted grouped policy gradient using TPO's standardized skill scores without the soft-target cross-entropy objective. |
| `TPOFullAction` | Single-sample full-action classification TPO, restricted to on-policy `mnist` (`delay=0`, `replay_capacity=0`, `inner_epochs=1`, clean rewards) so detached current logits serve as the old-policy anchor. |
| `TPOToken` / `GRPOToken` | Per-prefix candidate-simplex versions of TPO and GRPO for dense token-reward tasks (`token_reversal`, `masked_reversal`). Consume a dedicated `TokenCandidateBatch` rather than trajectory rollouts; require `delay=0`, `replay_capacity=0`, and clean non-binary rewards. |

## Influence and gating

| Method | Implementation details and limits |
| --- | --- |
| `DG` | Delightful Policy Gradient: multiplies the advantage by $\mathrm{sigmoid}(\text{advantage} \cdot \text{surprisal} / \eta)$. Faithful to the published update. |
| `Kondo` | Pre-screens batches before the learner forward pass using actor log-probs, finding threshold $\lambda$ by binary search to hit `--kondo_keep` and sampling $\mathrm{Bernoulli}(\mathrm{sigmoid}((\text{delight} - \lambda)/\eta))$. Faithful to Algorithm 1; wall-clock savings are small on tiny models, so the arm tests update semantics. |
| `DGToken` | Per-token return-to-go credit: token $t$ receives the fraction of remaining tokens answered correctly. Under `score_mask`, only scored positions enter the numerator and denominator, and unscored baselines are zeroed. In autoregressive tasks, unscored prefixes still condition scored suffixes, so this is a partial-credit benchmark rather than a causal oracle. |
| `ASPO` | Inverts the importance ratio ($\pi_{\text{old}}/\pi_{\text{new}}$) on positive-advantage tokens and keeps $\pi_{\text{new}}/\pi_{\text{old}}$ on negative ones, with one-sided asymmetric clipping. Faithful to the paper. Reduces to ungated `REINFORCE` at `delay=0`, `inner_epochs=1` because $\rho = 1$ identically. |
| `R2VPO` | Replaces hard ratio clipping with a quadratic ratio-variance penalty (`effective = ratio * (A - 2 * lam * (ratio - 1))`, with `lam` set by `--eta`, default 1.0) and no hard ratio cap. Reduces to ungated `REINFORCE` at `delay=0`, `inner_epochs=1` because $\rho = 1$ identically. |
| `DGEntropyGuard` | Wraps `DG` (ungrouped `_pg_core`, not `GRPO`) and downweights positive-advantage updates when the sampled action's current probability exceeds the mean action probability. Kept downstream of advantage computation as a local entropy-guard control. |

## Credit trees and geometry

| Method | Implementation details and limits |
| --- | --- |
| `TEMPO` | Nonparametric prefix-tree credit within grouped rollouts, adding a branch-gated TD term to the GRPO advantage so non-branching tokens reduce to GRPO. **Validity regime:** grouped rollouts with mixed rewards; once groups lose reward variance, prefix values go flat and the trainer exits early. |
| `MaxRL` | Normalizes centered rewards by the group mean rather than the standard deviation. **Validity regime:** clean binary rewards in $\{0, 1\}$ with grouped rollouts; outside binary rewards the maximum-likelihood equivalence breaks down. |
| `LogGrowth` | Kelly-optimal inverse-propensity weighting on exact-match successes. **Validity regime:** clean binary one-step bandits (`kl_weight=0`) where success reveals the target label. |
| `PMDMean` | Policy mirror descent regressing trajectory-level log-ratios toward context-centered reward (`tau` set by `--eta`, default 1.0). Uses exact $\mathbb{E}[R \mid x]$ when exposed by the task and falls back to the batch mean otherwise. |

## Replay, uncertainty, and dense correction

| Method | Implementation details and limits |
| --- | --- |
| `ReplayDG` / `FreshDG` | In-process batch replay buffer with optional exponential age decay (`FreshDG`). Built as freshness diagnostics rather than a production replay store. |
| `UncertaintyDG` / `FilteredDG` / `RewardVarianceDG` | All three use a lightweight batch-statistic proxy instead of a learned verifier-confidence model: within-group reward std when grouped, falling back to batch-wide reward std when ungrouped. That ungrouped fallback turns `FilteredDG` into a batch-level on/off switch in ungrouped sweeps. |
| `SelfDistillDG` / `SCOPELite` | Toy oracle-reviser methods trained on actor-generated prefixes. `SelfDistillDG` computes both its token-level DG advantage/gate and its gate-weighted dense cross-entropy directly from exact task labels (bypassing `batch.rewards`). `SCOPELite` keeps trajectory-reward DG (`_pg_core`) and adds dense CE on the suffix starting at the first wrong token of failed trajectories. Because both use error-free labels, speedups here do not directly predict learned-reviser performance. |
