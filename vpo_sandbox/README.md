# vpo_sandbox

A focused PyTorch sandbox for Vector Policy Optimization (VPO) on multi-objective, test-time-search tasks.

Scalar RL post-training implicitly assumes that deployment will draw a single answer from the policy under one fixed objective. When test-time search instead picks among multiple candidates across competing criteria, optimizing a single scalarized reward collapses probability mass onto one compromise answer and throws away search headroom. `vpo_sandbox` lives outside [`rl_sandbox/`](../rl_sandbox/) because fixing that assumption changes the batch contract itself: rather than scalar rollouts in `rl_sandbox.Batch`, each rollout here emits a *set* of `num_candidates` answers, each answer receives a *vector* reward, and group advantages come from a set-level score.

## Why the set reward produces diversity without a diversity bonus

VPO replaces single-answer reward with an expectation over random linear scalarizations of the best candidate in the set:

```math
R_{\text{set}}(x, Y) = \mathbb{E}_{w \sim \mathrm{Dirichlet}}\bigl[\max_{y \in Y} w^\top r(x, y)\bigr]
```

The geometry of this objective comes entirely from placing the maximum *inside* the expectation. For any candidate set $Y$, the inner term $\max_{y \in Y} w^\top r(x, y)$ is the support function of the convex hull of its reward vectors. By Jensen's inequality, averaging that maximum over simplex weights $w$ strictly rewards expanding the outer Pareto frontier of the candidate pool: two specialized answers that each win on a different region of weight space outscore two copies of a compromise answer that wins nowhere. Swapping the expectation inside the maximum collapses the objective to $\max_y (\mathbb{E}[w])^\top r(x, y)$, ordinary best-of-$n$ under one fixed average weight vector, with zero incentive for candidates to cover different trade-offs. Diversity therefore emerges directly from the estimator rather than from an auxiliary entropy or repulsion bonus.

Two implementation details keep the gradient clean inside GRPO. First, all rollout sets belonging to the same prompt group share one Monte Carlo batch of `--num_weight_samples` (default 16) Dirichlet draws. Reusing the same scalarizations across the group (common random numbers) pairs the comparison so within-group centering isolates differences in candidate-set coverage rather than Monte Carlo noise from independent weight samples. Second, the resulting group-normalized set advantage is broadcast uniformly to every candidate in the set inside a clipped PPO/GRPO surrogate. Because the reward is an indivisible property of the set, uniform broadcast reinforces specialized corner candidates alongside compromise candidates whenever the pool as a whole covers weight space well.

## Task, model, and bracketing baselines

`ParetoFrontTask` is a two-objective contextual bandit whose action table contains five Pareto-optimal points spanning `[1.00, 0.00]` through `[0.60, 0.60]` to `[0.00, 1.00]`, plus two dominated actions. `SetPolicy` combines a prompt embedding with per-slot embeddings through a shared MLP head so different candidate slots can specialize cleanly without importing a causal LM stack.

Two scalar baselines run through the same trainer and bracket VPO from opposite sides. `ScalarGRPO` (`--num_candidates 1`) trains single-answer rollouts under fixed deployment weights `gold_weights = [0.5, 0.5]`. `MultiRLVR` (`--num_candidates > 1`) keeps multi-candidate rollouts and the `max` operator, scoring each set by $\max_y w_{\text{gold}}^\top r(x, y)$ under the fixed deployment weights alone. Comparing `VPOGRPO` against `MultiRLVR` holds rollout count and best-of-$n$ selection fixed, isolating the exact contribution of averaging over sampled scalarizations. Both baselines enforce `--num_candidates` validation so misconfigured runs fail loudly. Large-LM domains and distributed rollout infrastructure stay out of scope.

## Running

VPO:

```bash
python -m vpo_sandbox.train \
  --method VPOGRPO \
  --batch_size 128 \
  --group_size 8 \
  --num_candidates 3 \
  --num_steps 500 \
  --eval_every 20 \
  --num_seeds 3
```

Single-answer scalar baseline:

```bash
python -m vpo_sandbox.train \
  --method ScalarGRPO \
  --num_candidates 1 \
  --batch_size 128 \
  --group_size 8
```

Multi-candidate scalar baseline:

```bash
python -m vpo_sandbox.train \
  --method MultiRLVR \
  --num_candidates 3 \
  --batch_size 128 \
  --group_size 8
```

## Reading the evaluation metrics

`ParetoFrontTask.evaluate` reports `best_at_1`, `best_at_3`, `best_at_9`, and `pool_diversity_l1`, and the four have to be read together. `best_at_k` draws multiple candidate sets per prompt and records the highest fixed-weight (`gold_weights = [0.5, 0.5]`) scalar reward among the first $k$ candidates; `pool_diversity_l1` measures mean pairwise $L_1$ distance in reward-vector space inside each generated `num_candidates` set (zero when `num_candidates=1`).

Either family alone can be satisfied trivially. A mediocre policy can achieve high `pool_diversity_l1` by emitting varied low-reward actions, while a collapsed scalar baseline can hit the maximum single-weight score (0.60 at `[0.60, 0.60]`) on `best_at_1` with zero diversity and zero search headroom. Under VPO, specialized slots span distinct Pareto trade-offs: `pool_diversity_l1` rises sharply and `best_at_9 - best_at_1` widens relative to the scalar baselines, while the candidate pool still recovers the 0.60 fixed-weight optimum within `best_at_3` and `best_at_9`.
