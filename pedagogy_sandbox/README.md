# pedagogy_sandbox

A small PyTorch testbed for [Pedagogical RL](https://noahziems.com/pedagogical-rl), testing how an answer-conditioned teacher can learn to write completions that a weaker student can imitate cleanly.

A teacher policy $\pi_{\text{teacher}}$ that sees the ground-truth answer can easily produce correct solutions to hard prompts. Running SFT on those completions can still destabilize the student policy $\pi_\theta$ whenever the teacher uses tokens that $\pi_\theta$ currently views as nearly impossible. Pedagogical RL puts student learnability directly into the teacher's RL reward, while letting the student downweight any remaining unlikely tokens during imitation.

## The task and alternating training loop

`HintedArithmeticTask` keeps the setup small enough to inspect by hand. Both $\pi_\theta$ (student) and $\pi_{\text{teacher}}$ start as identical copies of a small `CausalTransformer`, seeing different prompts for the same problem:

- **Student prompt $x$:** two input tokens followed by a query separator, e.g. `[2, 4, ?]`.
- **Teacher prompt $(x, c)$:** the same inputs plus a hint separator and the target modular sum `(2 + 4) mod 5 = 1`, e.g. `[2, 4, HINT, 1, ?]`.

Both policies emit a 3-token completion $y = (y_1, y_2, y_3)$ over 7 total actions (`completion_len=3`, `content_vocab_size=5`). Task reward $r(x, c, y)$ is 1 iff $y_3$ equals the modular sum. Because the first two scratch tokens are unconstrained, many completions earn reward 1 while having very different log-probabilities under $\pi_\theta$. Those scratch tokens give the learnability term room to steer $\pi_{\text{teacher}}$ toward solutions $\pi_\theta$ can follow.

At these default dimensions, random guessing hits the right final token $1/7$ of the time (about 14%), so `group_size=8` produces mixed-reward groups on about 71% of prompts from step 0. This toy therefore isolates the teacher reward and gated SFT mechanics rather than a zero-reward cold-start wall.

Each outer step alternates two updates:

1. **Teacher GRPO step:** $\pi_{\text{teacher}}$ samples `group_size` completions per prompt, the frozen student $\pi_\theta$ scores how unlikely each completion looks given only $x$, and $\pi_{\text{teacher}}$ updates via GRPO on the combined correctness-and-learnability reward.
2. **Student imitation step:** the updated teacher draws a fresh `group_size=1` batch of completions without filtering out wrong ones, and $\pi_\theta$ trains on them under a gated cross-entropy loss.

## Why the teacher reward multiplies correctness by a spike penalty

During the teacher step, each completion $y$ earns the product of task correctness and a learnability factor in $(0, 1]$:

```math
r_{\text{pedagogy}}(x, c, y) = r(x, c, y)\, \exp\bigl(-\lambda \cdot \text{spike penalty}(y \mid x)\bigr)
```

Here $\lambda$ is `--learnability_lambda`. Multiplying the two factors enforces an "and" condition: a wrong answer always earns 0 no matter how natural its tokens look to $\pi_\theta$, and a right answer $\pi_\theta$ cannot follow gets pushed toward 0. An additive penalty such as $r - \lambda \cdot \text{avg surprisal}$ (the `TeacherRL` ablation) lets a wrong completion buy back reward simply by emitting predictable tokens.

The penalty itself avoids a weakness of sequence-averaged negative log-likelihood. A completion that looks plausible on most positions but jumps through one nearly impossible token is still hard to imitate, yet averaging across all positions hides that single jump. `spike_learnability` measures each token's log-probability gap below the student's top choice:

```math
\text{gap}_t = \max_a \log \pi_\theta(a \mid x, y_{\lt t}) - \log \pi_\theta(y_t \mid x, y_{\lt t})
```

This gap is 0 when $\pi_\theta$ already ranks the teacher's token first and grows as the teacher moves off the mode of $\pi_\theta$. A length-normalized log-sum-exp at inverse temperature $\beta$ (`--spike_beta`, distinct from the KL coefficient in `rl_sandbox`) aggregates those gaps across positions:

```math
\text{spike penalty} = \frac{1}{\beta}\left(\log \sum_{t=1}^{T} \exp(\beta\,\text{gap}_t) - \log T\right)
```

As $\beta \to 0$, this reduces to the mean gap. At larger $\beta$ (default 5.0), it tracks the largest single-token jump so one alien token can veto an otherwise easy completion.

## How the student imitation gate works

In the imitation step, $\pi_\theta$ trains on teacher completions under stop-gradient token weights normalized per completion:

```math
w_t = \mathrm{sigmoid}\bigl(\kappa\,(\log \pi_\theta(y_t \mid x, y_{\lt t}) - \gamma)\bigr), \qquad \mathcal{L}_{\text{imitation}}(\theta) = -\frac{\sum_{t=1}^{T} \mathrm{sg}(w_t)\,\log \pi_\theta(y_t \mid x, y_{\lt t})}{\sum_{t=1}^{T} \mathrm{sg}(w_t)}
```

Here $\kappa$ is `--gate_kappa` and $\gamma$ is `--gate_gamma`. Weights are recomputed under the current $\pi_\theta$ on every batch so gating tracks what the student currently knows.

Notice the direction of the gate: plausible tokens get weight near 1, while highly unlikely tokens get weight near 0. That is the opposite of hard-example mining. Together, the teacher reward discourages completions with severe single-token jumps, and the student gate downweights residual jumps relative to the rest of the completion. Because weights are divided by $\sum_t w_t$ inside each completion, uniformly small weights across all tokens cancel out rather than halting updates. The gate filters selectively only when a completion mixes plausible tokens with isolated spikes.

## Baselines and running

Three methods run through the same trainer:

- `PedagogicalRL`: teacher GRPO on the multiplicative spike reward plus gated student SFT.
- `TeacherRL`: additive, average-NLL teacher reward ($r - \lambda \cdot \text{avg surprisal}$) plus plain student SFT.
- `StudentGRPO`: purely on-policy student GRPO with no teacher.

No multi-seed sweep tables are committed yet. Run the commands below to compare the three curves directly:

```bash
python -m pedagogy_sandbox.train \
  --method PedagogicalRL \
  --batch_size 96 \
  --group_size 8 \
  --num_steps 300 \
  --eval_every 20 \
  --num_seeds 3

python -m pedagogy_sandbox.train --method StudentGRPO
python -m pedagogy_sandbox.train --method TeacherRL
```

## Reading the diagnostics

Read the logged CSV columns in pairs to check whether the teacher and student stay aligned:

- `task_reward` beside `pedagogy_reward` and `learnability`: a widening gap shows $\pi_{\text{teacher}}$ solving the task via completions $\pi_\theta$ finds unlikely.
- `spike_penalty` beside `max_surprise_gap`: separates mildly unfamiliar completions from completions blocked by one hard token.
- `assim_gate_mean` beside `test_error` and `teacher_sample_task_reward`: if `assim_gate_mean` collapses toward 0 while teacher reward climbs, $\pi_{\text{teacher}}$ has drifted far off the distribution of $\pi_\theta$ and per-sequence normalization can no longer selectively filter wholly alien completions.
