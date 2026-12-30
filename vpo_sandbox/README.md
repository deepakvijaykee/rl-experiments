# vpo_sandbox

A small PyTorch testbed for Vector Policy Optimization (`VPO`, [arXiv:2605.22817](https://arxiv.org/abs/2605.22817)) on a two-objective bandit where test-time search picks from a set of completions.

Standard scalar RL assumes deployment wants one best answer under a single fixed objective. When deployment instead draws a pool of completions and picks the best one for whatever trade-off weights matter at test time, optimizing one fixed scalar reward collapses every sample onto a single compromise answer and destroys search diversity. VPO changes the rollout reward itself. Each rollout emits a set $Y$ of $M$ (`num_candidates`) completions, each completion receives a vector reward $r(x, y)$, and GRPO advantages come from scoring the whole set.

## The 2D Pareto task and why set reward creates diversity

`ParetoFrontTask` keeps the geometry simple enough to check by hand. Each prompt $x$ has 7 actions with 2D vector rewards: five Pareto-optimal points spanning `[1.00, 0.00]`, `[0.85, 0.25]`, `[0.60, 0.60]`, `[0.25, 0.85]`, and `[0.00, 1.00]`, plus two dominated points (`[0.30, 0.20]` and `[0.05, 0.05]`), permuted per prompt.

VPO scores a candidate set $Y$ of $M$ completions by drawing random objective weights $w \sim \mathrm{Dirichlet}(1, \dots, 1)$ and averaging the score of whichever completion in $Y$ wins under each draw:

```math
Y = \{y^{(1)}, \dots, y^{(M)}\}, \qquad R_{\text{set}}(x, Y) = \mathbb{E}_{w \sim \mathrm{Dirichlet}}\!\left[\max_{y \in Y} w^\top r(x, y)\right] \;\ge\; \max_{y \in Y} \bigl(\mathbb{E}_w[w]\bigr)^\top r(x, y)
```

Placing the maximum *inside* the expectation is the entire mechanism. By Jensen's inequality, swapping the expectation inside the maximum collapses the objective back to ordinary best-of-n under one average weight vector.

A two-line check on this 2D task under uniform weights $w = (t, 1 - t)$ shows why diversity appears with no explicit entropy or repulsion bonus:

- Three copies of the compromise optimum `[0.60, 0.60]` always score 0.60.
- A three-point frontier containing `[1.00, 0.00]`, `[0.60, 0.60]`, and `[0.00, 1.00]` uses `[0, 1]` for $t$ below 0.4, `[0.6, 0.6]` for $0.4 \le t \le 0.6$, and `[1, 0]` for $t$ above 0.6, averaging 0.76.

Any extra completion that expands the frontier raises the integral, while duplicate copies add zero.

## Policy, GRPO update, and baselines

`SetPolicy` combines a prompt embedding with learned per-slot embeddings through a shared MLP head, outputting logits for each of the `num_candidates` slots. Giving each slot its own embedding is a deliberate toy simplification. It lets slots specialize cleanly onto distinct Pareto points without running an autoregressive LM, though real LLM search draws i.i.d. completions from one shared policy $\pi_\theta$ rather than indexed slots.

Inside GRPO, all rollout sets in the same prompt group share one Monte Carlo batch of `--num_weight_samples` (default 16) Dirichlet weights, so within-group centering compares differences in completion coverage rather than random weight noise. The resulting group-standardized set advantage $A_i$ is broadcast uniformly to every completion in the set inside a clipped GRPO objective, reinforcing specialized corner actions alongside compromise actions whenever the full set scores well.

Two baselines bracket `VPOGRPO` in the same trainer:

- `ScalarGRPO` (`--num_candidates 1`): single-answer rollouts under fixed evaluation weights `gold_weights = [0.5, 0.5]`.
- `MultiRLVR` (`--num_candidates > 1`): multi-answer rollouts scored by $\max_{y \in Y} w_{\text{gold}}^\top r(x, y)$ under the fixed `[0.5, 0.5]` weights alone.

Comparing `VPOGRPO` against `MultiRLVR` holds sample count and best-of-n selection fixed, isolating the effect of averaging over random weights $w$. Misconfigured `--num_candidates` values raise an error. Multi-seed sweep tables have not been added yet, and the commands below reproduce all three baselines locally in seconds.

## Running

```bash
# VPO
python -m vpo_sandbox.train \
  --method VPOGRPO \
  --batch_size 128 --group_size 8 --num_candidates 3 \
  --num_steps 500 --eval_every 20 --num_seeds 3

# Single-answer and multi-answer fixed-weight baselines
python -m vpo_sandbox.train --method ScalarGRPO --num_candidates 1 --batch_size 128 --group_size 8
python -m vpo_sandbox.train --method MultiRLVR --num_candidates 3 --batch_size 128 --group_size 8
```

## Reading the evaluation metrics

`ParetoFrontTask.evaluate` draws 12 candidate sets per prompt and reports `mean_scalar_reward`, `best_at_1`, `best_at_3`, `best_at_9`, and `pool_diversity_l1`. Read `best_at_k` carefully: it scores candidates strictly against fixed `gold_weights = [0.5, 0.5]`, where `[0.60, 0.60]` is the unique global optimum (0.60) and the corners `[1, 0]` and `[0, 1]` score 0.50. `pool_diversity_l1` measures mean pairwise $L_1$ distance between reward vectors inside each `num_candidates` set (0 when `num_candidates=1`).

Because `SetPolicy` indexes candidates by slot, `best_at_1` reads slot 0 alone. Under `ScalarGRPO` and `MultiRLVR`, every slot collapses onto `[0.60, 0.60]`, hitting 0.60 on `best_at_1` with `pool_diversity_l1 = 0`. Under `VPOGRPO`, slots specialize across the frontier: `pool_diversity_l1` climbs sharply and `best_at_1` drops below 0.60 whenever slot 0 specializes to a corner, while `best_at_3` and `best_at_9` still recover the 0.60 midpoint optimum. The actual test-time search gain of VPO (0.76 vs 0.60) appears when deployment weights vary across trade-offs. Currently `evaluate` checks fixed `[0.5, 0.5]` recovery alongside diversity rather than logging that random-weight frontier score separately.
