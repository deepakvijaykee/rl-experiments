# pedagogy_sandbox

A toy sandbox for Pedagogical RL, implementing the core algorithmic structure of [Pedagogical RL](https://noahziems.com/pedagogical-rl).

This package addresses the intersection of two bottlenecks exposed elsewhere in the repository. [`learnability_sandbox/`](../learnability_sandbox/) shows why purely on-policy RL stalls in the cold regime: when a student cannot yet solve a task, every rollout fails, group-centered advantages vanish, and extra on-policy sampling creates no task direction. Privileged rollout acquisition crosses that barrier by letting a teacher that sees the answer generate correct trajectories, yet blindly imitating a privileged teacher walks straight into the support-mismatch wall studied in [`opd_sandbox/`](../opd_sandbox/): a correct trajectory far outside the student's current distribution forces large, destabilizing imitation updates.

Pedagogical RL resolves both problems by making student learnability part of the teacher's RL reward. Because each step maintains two policies (initialized as copies of the same base `CausalTransformer`) and two prompt views, a privileged teacher seeing $(x, c)$ and an unprivileged student seeing only $x$, the protocol does not fit `rl_sandbox.Batch` and lives in its own package.

## Why the teacher reward is multiplicative and spike-aware

During the teacher step, rollouts sampled from the privileged teacher are scored by the frozen student and rewarded with the product of task correctness and a learnability factor in $(0, 1]$:

```math
R_{\text{pedagogy}} = R(x, c, \tau)\, G_{\text{spike}}(\tau \mid x), \qquad G_{\text{spike}}(\tau \mid x) = \exp\bigl(-\lambda \cdot \text{spike\_penalty}\bigr)
```

where $\lambda$ is `--learnability_lambda`. Multiplying the two factors enforces a strict conjunction: an incorrect solution earns zero regardless of how familiar its tokens look to the student, and a correct solution the student cannot follow is discounted toward zero. An additive penalty such as $R - \lambda \cdot \mathrm{NLL}$ (implemented here as the `TeacherRL` ablation) allows a wrong completion to buy back reward simply by being predictable, introducing a real trade-off between correctness and ease that the product form forbids.

The learnability penalty itself is designed around a single failure mode of sequence averages. A trajectory that matches the student comfortably on nineteen tokens but jumps through one impossible step is not a learnable trajectory, yet averaging surprisal across all twenty positions washes that single blocking step out. `spike_learnability` instead measures the per-position surprise gap under the frozen student,

```math
\text{gap}_t = \max_a \log \pi_{\text{student}}(a \mid s_t) - \log \pi_{\text{student}}(a_t \mid s_t)
```

which vanishes when the student already ranks the teacher's token first and grows as the teacher moves further off the student's mode. Those gaps are aggregated across positions with a length-normalized log-sum-exp at inverse temperature $\beta$ (`--spike_beta`):

```math
\text{spike\_penalty} = \frac{1}{\beta}\left(\log \sum_{t=1}^{T} \exp(\beta\,\text{gap}_t) - \log T\right)
```

As $\beta \to 0$, this converges to the mean surprise gap; as $\beta$ grows, it approaches the maximum gap across the trajectory, allowing a single blocking token to veto an otherwise comfortable solution.

## Why the student assimilation gate suppresses surprising tokens

After updating the teacher with GRPO, the student assimilates a fresh batch of `group_size=1` teacher rollouts under a token-level cross-entropy loss weighted by $\mathrm{sigmoid}\bigl(\kappa\,(\log \pi_{\text{student}}(a_t \mid s_t) - \gamma)\bigr)$ (`--gate_kappa`, `--gate_gamma`), normalized by the sum of weights per sequence. Notice the direction of the gate: it assigns weight near 1 to tokens the student already finds somewhat plausible and weight near 0 to tokens it finds highly surprising. That is the exact opposite of hard-example mining, and it aligns the two halves of the algorithm around the same boundary. The teacher reward filters out trajectories containing severe surprise spikes, and the student gate skips any residual spikes that still slip through, keeping imitation inside the student's reachable neighborhood. Gate weights are recomputed under the live student on every assimilation batch rather than cached from the teacher rollout so gating always tracks the student's current distribution.

## Task, baselines, and scope

`HintedArithmeticTask` gives the student two input tokens and asks for a short completion ending in their modular sum; the privileged teacher sees the same inputs plus the target answer. Because the intermediate scratch tokens before the final answer are unconstrained, many distinct trajectories achieve task reward 1 while differing sharply in how natural they look to the student. Those scratch positions give the learnability term real degrees of freedom to select over.

Three methods run through the same alternating loop: `PedagogicalRL` (teacher GRPO on $R \cdot G_{\text{spike}}$ plus surprisal-gated student imitation), `TeacherRL` (additive, spike-oblivious teacher reward $R - \lambda \cdot \text{avg\_surprisal}$ followed by plain student SFT), and `StudentGRPO` (purely on-policy student GRPO with no teacher). Large-model serving, learned process verifiers, distributed rollout workers, and benchmark claims on the original post's MATH or RiR evaluations remain out of scope.

## Running

```bash
python -m pedagogy_sandbox.train \
  --method PedagogicalRL \
  --batch_size 96 \
  --group_size 8 \
  --num_steps 300 \
  --eval_every 20 \
  --num_seeds 3
```

Baselines:

```bash
python -m pedagogy_sandbox.train --method StudentGRPO
python -m pedagogy_sandbox.train --method TeacherRL
```

## Reading the training diagnostics

The logged metrics reveal whether the two-policy loop stays coupled when read in pairs:

- `task_reward` beside `pedagogy_reward` (and `learnability`): a widening gap shows the teacher solving the task through trajectories the student cannot absorb.
- `spike_penalty` beside `max_surprise_gap`: distinguishes uniformly slightly unfamiliar completions from completions blocked by one hard token.
- `assim_gate_mean` beside `test_error` and `teacher_sample_task_reward`: if `assim_gate_mean` collapses toward zero, student assimilation has quietly stalled even while the teacher's own accuracy continues to rise.
