# rl-experiments

This repository is a suite of small PyTorch sandboxes for dissecting how reinforcement learning post-training methods actually move a policy.

Most post-training papers organize progress around benchmark leaderboards, where large batches, long horizons, and distributed rollout workers smooth over the underlying training dynamics. When a large run stalls or collapses entropy, the failure surfaces only after days of compute, and by then it is hard to tell whether the cause was reward sparsity, off-policy drift, noisy verification, or advantage normalization. Working with small models and short horizons on a single GPU inverts that trade-off. Every gradient update, importance ratio, entropy shift, and group advantage stays directly visible, making it practical to isolate mechanisms before testing them at scale.

## How the six packages fit together

The repository follows one progression from signal existence to update mechanics to structural extensions of the rollout contract.

Before comparing update rules, an online RL run has to clear a more basic threshold: the current policy, the environment, and the rollout budget must jointly produce contrasting rewards. [`learnability_sandbox/`](learnability_sandbox/) studies that upstream boundary, combining an analytically tractable unique-path task with empirical analyses of released chess checkpoints and puzzle curves. It characterizes when a task population has usable gradient signal, why group-RL curves follow log-linear windows, and how pretraining and SFT reshape the reservoir of learnable tasks.

Once batches contain contrasting outcomes, [`rl_sandbox/`](rl_sandbox/) asks how an optimizer should spend them. It pairs small bandit and sequence tasks with a registry of scalar-reward update rules (`PG`, `GRPO`, `DrGRPO`, `DAPOLite`, `TPO`, `DG`, `Kondo`, `ASPO`, `R2VPO`, `TEMPO`, `MaxRL`, and targeted ablations). Its reproduction commands, result tables, and per-method scope notes live under [`rl_sandbox/analysis/`](rl_sandbox/analysis/).

The remaining four packages each step outside the scalar on-policy RL contract where `rl_sandbox` reaches a structural limit:

- **Dense teacher supervision instead of sparse reward:** [`opd_sandbox/`](opd_sandbox/) probes on-policy distillation on toy sequence tasks with a full-support oracle teacher, isolating gradient-estimator variance, top-k support truncation, warmup thresholds, and teacher sharpness.
- **Crossing the cold boundary with privileged context:** [`pedagogy_sandbox/`](pedagogy_sandbox/) implements Pedagogical RL, where a privileged self-teacher conditioned on the answer learns via GRPO to produce solutions that are both correct and absorbable by a frozen student, which then assimilates them through surprisal-gated imitation. Because each step maintains two policies and two prompt views, it cannot share `rl_sandbox.Batch`.
- **Preserving candidate diversity under vector rewards:** [`vpo_sandbox/`](vpo_sandbox/) isolates Vector Policy Optimization on a two-objective Pareto bandit. When test-time search selects among multiple candidates, training must score whole candidate sets across sampled scalarizations rather than collapsing onto one compromise answer.
- **Credit propagation across dynamic rollout trees:** [`rlm_grpo/`](rlm_grpo/) scales beyond toy models to train small causal LMs (0.5–0.6B) with GRPO inside a persistent Python REPL, where root trajectories recursively spawn child sub-agents and tree topology varies from rollout to rollout.

## Quick start

```bash
pip install -e .

python -m rl_sandbox.train --task token_reversal --method TPO \
  --batch_size 96 --group_size 8 --inner_epochs 4 \
  --num_steps 300 --eval_every 20 --num_seeds 3

python -m vpo_sandbox.train --method VPOGRPO \
  --batch_size 128 --group_size 8 --num_candidates 3 \
  --num_steps 300 --eval_every 20 --num_seeds 3

python -m pedagogy_sandbox.train --method PedagogicalRL \
  --batch_size 96 --group_size 8 \
  --num_steps 300 --eval_every 20 --num_seeds 3

python -m opd_sandbox.train --task reversal --method OPDReverseKL \
  --batch_size 64 --num_steps 300 --eval_every 20

python -m learnability_sandbox.train \
  --horizon 3 --initial_correct_probability 0.5 \
  --group_size 8 --groups_per_step 64 \
  --num_steps 200 --num_seeds 3
```

The base installation includes `python-chess`, covering `rl_sandbox`, `vpo_sandbox`, `pedagogy_sandbox`, `opd_sandbox`, and the analytical and puzzle-topology modules of `learnability_sandbox`. Optional extras add model-heavy dependencies:

- `pip install -e ".[lm-bandit]"` for the Hugging Face causal-LM bandit task in `rl_sandbox`
- `pip install -e ".[rlm]"` for [`rlm_grpo/`](rlm_grpo/)
- `pip install -e ".[chess-paper]"` for loading released chess checkpoints and deconvolving curves in `learnability_sandbox` (`transformers` and `scipy`)

To regenerate the six `rl_sandbox` evidence figures after running the sweeps in [`rl_sandbox/analysis/sweep_manifest.md`](rl_sandbox/analysis/sweep_manifest.md):

```bash
python rl_sandbox/analysis/plot_evidence.py
```

## Seven design axes behind post-training updates

Post-training papers usually group algorithms by lineage: PPO, GRPO, DPO, rejection sampling, or distillation. That taxonomy often obscures the decision that actually governs a run. Two methods from the same family can make opposite bets on advantage scaling or off-policy weighting, while methods from distant lineages share the same failure mode. A more practical decomposition follows the lifecycle of a training batch across seven design axes.

The first two axes take a collected reward signal as given and ask how to spend it. **Sample weighting** turns each rollout's advantage and surprisal into gradient credit. Plain policy gradient weights linearly by advantage, and GRPO standardizes advantages within each prompt group. Delightful Policy Gradient (`DG`, [arXiv:2603.14608](https://arxiv.org/abs/2603.14608)) gates the advantage by $\mathrm{sigmoid}(\text{advantage} \cdot \text{surprisal} / \eta)$, while `Kondo` ([arXiv:2603.20526](https://arxiv.org/abs/2603.20526)) applies the same gate stochastically before the learner forward pass to screen out low-delight batches. Because surprisal $-\log \pi(a \mid s)$ is non-negative, the gate treats successes and failures asymmetrically: surprising wins saturate near 1 and receive full credit, surprising losses shrink toward 0 and get damped, and predictable outcomes hover near 0.5. Target Policy Optimization (`TPO`) sidesteps reweighting altogether by turning the rollout group into an anchored soft target distribution over sampled candidates. **Credit granularity** then determines whether reward lands on an entire trajectory, on branching points of a rollout tree (`TEMPO`, `rlm_grpo`), or on individual tokens (`DGToken`, `TPOToken`).

The next three axes govern what happens when the signal is stale, noisy, or pushed through an aggressive optimizer. **Staleness and replay** (`ReplayDG`, `FreshDG`) balance variance reduction against policy drift: recycling past rollouts increases effective sample count, but importance ratios become unreliable once the learner moves beyond the actor's freshness window. **Reward uncertainty** arises whenever rewards come from proxy verifiers or judges that produce false positives. `rl_sandbox` holds one uncertainty proxy fixed (reward standard deviation) and injects it at three points: inside the delight gate (`UncertaintyDG`), as a smooth denominator $1 / (1 + c\,\sigma)$ shrinking the advantage (`RewardVarianceDG`), or as a hard keep-or-drop threshold (`FilteredDG`). On the importance-ratio side, `ASPO` ([arXiv:2510.06062](https://arxiv.org/abs/2510.06062)) inverts the ratio on positive-advantage tokens to amplify rare wins under off-policy drift, whereas `R2VPO` ([arXiv:2601.03320](https://arxiv.org/abs/2601.03320)) replaces hard clipping with a ratio-variance penalty so rare breakthroughs are preserved without being zeroed at a clip wall. **Optimization geometry** tracks how normalization, clipping, and KL terms interact over repeated inner epochs, where a poorly matched combination can collapse policy entropy in under a hundred steps while loss curves still look healthy.

The final two axes step outside the scalar update entirely. **Privileged rollout acquisition** (`pedagogy_sandbox/`) asks how to generate trajectories that cross the cold learnability wall without falling outside the student's support. **Candidate-set coverage under vector rewards** (`vpo_sandbox/`) asks how to optimize an entire search pool across multiple trade-offs rather than collapsing onto a single scalarized optimum.

## What the `rl_sandbox` sweeps show

The six findings below come from compact three-seed GPU sweeps at `batch_size=96` on toy sequence tasks. Because absolute error depends on horizon and model capacity, the conclusions rest on method orderings and qualitative failure shapes that held cleanly across seeds. Complete tables reporting mean and sample standard deviation (SD) across seeds live in [`rl_sandbox/analysis/results_matrix.md`](rl_sandbox/analysis/results_matrix.md). `vpo_sandbox` and `pedagogy_sandbox` are newer companion packages documented through their contracts first, and `learnability_sandbox` reports its own seven empirical results in its README.

### 1. Anchored candidate targets beat clipped group policy gradients without burning entropy

On clean `token_reversal` with `group_size=8` and `inner_epochs=4`, `TPO` finishes at 0.24 test error (SD 0.06) compared to 0.35 (SD 0.01) for `GRPO`. Faster collapse does not explain the gap: `TPO` finishes with entropy close to `DG` (0.41 vs 0.47) and never drops below 0.1, whereas `GRPO` crosses 0.1 around step 53.

Both algorithms update on all eight rollouts in every group, so the difference lies in update geometry rather than rollout utilization. `GRPO` applies an independent token-level clipped PPO surrogate to each rollout, pushing every unclipped token by its z-scored reward across all four inner epochs. `TPO` instead solves a local KL-regularized policy-improvement step on the discrete simplex of the $K$ sampled candidates: it constructs the anchored target $q_i \propto p_{\text{old}, i}\exp(\text{skill}_i / \eta)$, where $p_{\text{old}} = \mathrm{softmax}(\log \pi_{\text{old}}(y))$, and fits the current candidate softmax $p$ to $q$ by cross-entropy. The resulting gradient $\sum_i (q_i - p_i)\nabla_\theta \log \pi_\theta(y_i)$ is bounded and naturally self-damping. As the learner shifts probability toward better candidates across inner epochs, $p$ approaches $q$ and the gradient decays smoothly toward zero rather than driving repeatedly into a hard clip boundary.

### 2. Replay stability is governed by sample age, not buffer capacity

On delayed `token_reversal` (`delay=4`), a replay buffer of capacity 5 trains cleanly (0.49–0.50 test error, no collapse), whereas capacity 32 drives unweighted `ReplayDG` to chance (1.00 error). Describing that outcome as a capacity limit mistakes a surface hyperparameter for the underlying mechanism.

Replay trades gradient variance (set by effective sample count) against off-policy bias (set by how far the learner has moved since a batch was sampled). With capacity 5 and minimum delay 4, every eligible batch in the buffer is forced to be exactly 4 steps old, leaving no age spread for freshness weighting to exploit; `FreshDG` accordingly tracks delayed `DG` closely. Expanding capacity to 32 lets mean sample age climb to 16–18 steps, far beyond the learner's freshness window, so averaged updates pull toward obsolete policies and destroy entropy. Adding exponential freshness decay (`--replay_age_decay 0.5`) lowers effective sample age to 7.4 steps and restores delayed-`DG` accuracy (0.50). Buffer capacity alone cannot tell a reader whether replay is in a safe regime; the effective age distribution has to be reported beside it.

### 3. Per-token credit routes existing reward signal; it cannot manufacture signal

On `masked_reversal`, where the reward scores only the trailing suffix, `TPOToken` drives scored-suffix error to 0.00 within 300 steps while unscored prefix positions remain near chance (0.49). `DGToken` also improves the scored suffix over sequence-level `DG` (0.29 vs 0.33), while hurting the unscored prefix (0.63 vs 0.47).

The token-level gradient $\nabla_\theta \log \pi(a_t \mid s_t)\, A_t$ makes the boundary plain. Whenever the reward assigns no credit to a position, $A_t = 0$ and no refinement of credit routing can produce a nonzero update there. Per-token credit pays off when sequence-level attribution is diluting localized reward signal; when the bottleneck is reward silence on part of the problem, changing the credit rule cannot fix it, and only denser supervision or reward shaping can. Reading scored-suffix error without the unscored column hides that distinction completely.

### 4. Reward-noise heuristics choose calibration points on an accuracy-versus-exploration trade-off

Under 20% rare-token false-positive noise (`false_positive_rare_token`), the tension in delight-style updates becomes sharp: on clean tasks, rare surprising wins are genuine breakthroughs, whereas under an asymmetric noisy verifier those same rare surprising wins are disproportionately false positives. No heuristic without ground truth filters noise for free; each trades lost true signal against absorbed false signal, and the cost surfaces in policy entropy as much as in test error.

In this sweep, `UncertaintyDG` and `RewardVarianceDG` keep exploration healthy (1.01 and 0.79 entropy, near `DG`'s 0.96) while paying a modest penalty in error (0.40 and 0.39 vs 0.38). `FilteredDG` highlights how strongly the uncertainty proxy itself can confound a method comparison: in ungrouped runs, the shared proxy falls back to the batch-wide reward standard deviation, turning a per-sample filter into a binary batch switch. At threshold 0.5 almost every batch passes and `FilteredDG` reproduces `DG` (0.38); at threshold 0.2 almost every batch is dropped and error climbs to 0.65.

`ASPO` and `R2VPO` finish with slightly lower error (0.37–0.38) and far lower entropy (0.15 and 0.18). One structural caveat governs how those two rows should be read: because this sweep runs strictly on-policy (`delay=0`, `inner_epochs=1`), the importance ratio is identically 1 on every token, so neither `ASPO`'s ratio inversion nor `R2VPO`'s ratio-variance penalty is active. Both arms therefore act as ungated policy-gradient baselines against gated `DG`, explaining why their error and entropy nearly match each other. Isolating their ratio-handling differences requires off-policy drift (`delay > 0` or `inner_epochs > 1`).

### 5. GRPO entropy collapse begins in group standardization, upstream of ratio clipping

On clean `token_reversal`, `GRPO` drops below 0.1 entropy around step 53 (SD 12), roughly twice as fast as ungated on-policy updates (`ASPO` and `R2VPO` at steps 107–113, where $\rho = 1$ identically). `DG` (0.47 final entropy) and `TPO` (0.41) never collapse across 300 steps, and adding a sampled-action probability guard on top of `DG` (`DGEntropyGuard`) only nudges final entropy from 0.47 to 0.48.

The trigger in `GRPO` is within-group reward standardization, $A_i = (R_i - \mu)/\sigma$. Once a task becomes easy enough that most rollouts in a group agree, $\sigma$ shrinks toward zero and standardization inflates tiny raw reward gaps into order-one advantages. On the first inner epoch, $\pi_\theta = \pi_{\text{old}}$, so the importance ratio is 1 and PPO clipping is completely inactive; easy, low-variance groups therefore dominate the batch gradient relative to noisier groups. Across later inner epochs, clipping zeros gradients once the ratio leaves $[1-\epsilon, 1+\epsilon]$, capping single-step excursion without dampening the amplified advantages inside the trust region or altering their direction. Repeated trust-region-sized steps aligned with minor group noise drain entropy rapidly. This diagnosis matches why recent fixes act upstream of symmetric ratio clipping, dropping $1/\sigma$ normalization (`DrGRPO`) or decoupling clip bounds alongside dynamic group filtering (`DAPO`). Both are implemented in `rl_sandbox` (`DrGRPO`, `DAPOLite`) for direct ablation.

### 6. Dense oracle correction accelerates chain tasks, but the result belongs to the oracle

On `chain_reversal`, 300 steps is under-budget and separates nothing: even supervised `CE` remains near 0.99 exact-match error. Extending to 1500 steps reverses the picture. `SelfDistillDG` first reaches zero exact-match error around step 467 and `SCOPELite` around step 533, finishing 200 to 270 steps ahead of `CE` at step 733.

Two factors produce that lead, and both keep the result from transferring directly to realistic deployments. First, both methods rely on ground-truth task labels as an error-free reviser: `SelfDistillDG` computes its token-level DG advantage, gate, and gate-weighted dense cross-entropy directly from exact labels (bypassing `batch.rewards`), while `SCOPELite` combines trajectory-reward DG with dense cross-entropy on the suffix starting at the first error. Second, both train on actor-generated prefixes whereas supervised `CE` teacher-forces on ground-truth prefixes, which cuts exposure bias under greedy evaluation. Replacing the oracle labels with a fallible learned reviser or process reward model reintroduces the exact teacher-quality and support-mismatch risks isolated in [`opd_sandbox/`](opd_sandbox/). Dense correction becomes a practical lever only if this speedup degrades gracefully as reviser accuracy falls.

## Evidence plots

Means and standard errors across three seeds from [`rl_sandbox/analysis/plot_evidence.py`](rl_sandbox/analysis/plot_evidence.py), plotted as full learning curves so stalls and collapses remain visible.

| Influence | Reward noise |
| --- | --- |
| ![Clean token-reversal learning curves](rl_sandbox/analysis/figures/influence.png) | ![False-positive reward-noise learning curves](rl_sandbox/analysis/figures/reward_noise.png) |

| Replay | Partial credit |
| --- | --- |
| ![Replay freshness trajectories under delay](rl_sandbox/analysis/figures/replay.png) | ![Masked-reversal scored and unscored trajectories](rl_sandbox/analysis/figures/partial_credit.png) |

| Dense correction | Entropy |
| --- | --- |
| ![Reward-chain dense correction trajectories](rl_sandbox/analysis/figures/dense_correction.png) | ![Entropy and accuracy trajectories](rl_sandbox/analysis/figures/entropy.png) |

## Two predictions worth testing at larger scale

These toy mechanisms yield two clean falsifiable predictions for larger models.

First, scale pushes on `TPO`'s lead over `GRPO` from opposite directions. A stronger base policy concentrates probability mass tightly around a few plausible continuations, leaving less candidate spread for `TPO`'s simplex target to exploit. At the same time, richer reward signals such as multi-criterion judges or step-level verifiers put finer structure into `TPO`'s soft targets. A matched-rollout comparison on a 1B-class model would show which force wins once base competence is high.

Second, if `GRPO`'s entropy collapse truly originates in $1/\sigma$ standardization rather than trust-region width, the two interventions should separate cleanly at scale. Holding the clip band fixed while removing reward-std normalization (`DrGRPO`) should slow entropy decay across base-model sizes, whereas keeping standardization and tightening $\epsilon$ should barely move it. If tightening the clip slows decay comparably at scale, then multi-epoch ratio drift plays a larger role than the toy captures. That outcome is equally useful because it localizes where the small-scale mechanism stops transferring.

## Scope and verification

Every method in `rl_sandbox` preserves the core update rule, credit scheme, and normalization of its published counterpart while stripping out distributed rollout workers, learned critics, and production serving layers. Where a configuration violates an estimator's mathematical validity regime, such as running `MaxRL` on continuous rewards or `LogGrowth` on multi-step sequences, the trainer raises an error rather than logging misleading curves. Exact scoping details appear in [`rl_sandbox/analysis/implementation_scope.md`](rl_sandbox/analysis/implementation_scope.md).

The companion packages apply the same discipline. `vpo_sandbox` faithfully implements VPO's set-reward estimator on a toy Pareto bandit without large-LM domains; `pedagogy_sandbox` retains privileged teacher GRPO, product-form spike-aware learnability, and surprisal-gated assimilation on modular arithmetic; `opd_sandbox` holds teacher quality fixed with an oracle distribution so distillation mechanics stay legible; and `learnability_sandbox` combines its closed-form analytical environment with pinned released chess checkpoints and curves.

Quick smoke verification across all packages:

```bash
python -m compileall -q rl_sandbox vpo_sandbox pedagogy_sandbox \
  opd_sandbox learnability_sandbox rlm_grpo

python -m rl_sandbox.train --task token_reversal --method DG \
  --batch_size 16 --num_steps 2 --eval_every 1 --num_seeds 1 \
  --output /tmp/rl_sandbox_smoke.csv --verbose false
python -m vpo_sandbox.train --num_steps 2 --eval_every 1 --num_seeds 1 \
  --batch_size 8 --group_size 4 --inner_epochs 1 \
  --output /tmp/vpo_sandbox_smoke.csv --verbose false
python -m pedagogy_sandbox.train --num_steps 2 --eval_every 1 --num_seeds 1 \
  --batch_size 8 --group_size 4 \
  --output /tmp/pedagogy_sandbox_smoke.csv --verbose false
python -m opd_sandbox.train --task reversal --method OPDReverseKL \
  --batch_size 8 --num_steps 2 --eval_every 1 --num_seeds 1 \
  --output /tmp/opd_sandbox_smoke.csv --verbose false
python -m learnability_sandbox.train --horizon 2 --group_size 4 \
  --groups_per_step 8 --num_steps 2 --num_seeds 1 \
  --output /tmp/learnability_smoke.csv --verbose false
```
