# rl-experiments

Small PyTorch sandboxes for testing how reinforcement learning post-training algorithms move a language model policy.

Most post-training papers report benchmark scores on large distributed setups. Big batches, long completions, and asynchronous rollout workers blur the mechanics of individual updates. When a large run stalls or loses entropy two days in, it is hard to tell whether the cause was sparse rewards, off-policy lag, noisy verifiers, or advantage scaling.

Shrinking the model to a two-layer transformer on short synthetic sequences lets you inspect every gradient update, importance ratio, and entropy drop on one GPU in minutes. You can isolate one mechanism at a time before spending real compute.

## The main bench: reversing 10-bit strings

The core experiments live in [`rl_sandbox/`](rl_sandbox/) and use a minimal sequence task called `token_reversal`. The model sees a 10-token binary prompt (`0` and `1`), followed by a separator token (`<sep>`), and must output the reversed string.

Because the output softmax covers all three tokens (`0`, `1`, and `<sep>`), a randomly initialized policy starts near 0.67 per-token error and entropy $\ln 3 \approx 1.10$. Learning never to emit `<sep>` and guessing randomly among `0` and `1` gives 0.50 error.

Unless noted otherwise, every sweep below trains a two-layer `d_model=64` transformer across three seeds at `batch_size=96` with fractional per-token reward. Full tables live in [`rl_sandbox/analysis/results_matrix.md`](rl_sandbox/analysis/results_matrix.md), and exact reproduction commands live in [`rl_sandbox/analysis/sweep_manifest.md`](rl_sandbox/analysis/sweep_manifest.md).

## What happens when you stress-test post-training updates

The six sweeps in `rl_sandbox` follow one progression. We start with clean on-policy data, trace how entropy collapses, add off-policy lag and noisy rewards, and finish on partially scored and sparse-reward sequences.

### 1. Clean on-policy updates and why GRPO collapses entropy faster than TPO

| Clean learning curves | Entropy trajectories |
| --- | --- |
| ![Clean token-reversal learning curves](rl_sandbox/analysis/figures/influence.png) | ![Entropy and accuracy trajectories](rl_sandbox/analysis/figures/entropy.png) |

On clean `token_reversal` with $G = 8$ completions per prompt and 4 inner optimization epochs per batch, Target Policy Optimization (`TPO`, [arXiv:2604.06159](https://arxiv.org/abs/2604.06159)) reaches 0.24 test error (SD 0.06). It drops fastest early and pulls ahead again after step 200. `GRPO` ([arXiv:2402.03300](https://arxiv.org/abs/2402.03300)) plateaus at 0.35 (SD 0.01), and ungrouped Delightful Policy Gradient (`DG`, [arXiv:2603.14608](https://arxiv.org/abs/2603.14608)) finishes at 0.33 (SD 0.004).

`TPO` does not buy that gain by collapsing policy entropy. It finishes at entropy 0.41, close to `DG` at 0.47, and never drops below 0.1. `GRPO` crosses 0.1 entropy around step 53 (SD 12) and ends at 0.05 despite its default KL penalty (`--grpo_beta 0.04`).

The cleanest comparison is between `TPO` and `GRPO`. Both sample 8 completions $y_1, \dots, y_G$ per prompt $x$ from the frozen rollout policy $\pi_{\text{old}}$, run 4 inner epochs per batch, and compute the same group-standardized advantage from each completion reward $r_i$:

```math
A_i = \frac{r_i - \mu}{\sigma}
```

Here $\mu$ and $\sigma$ are the mean and population standard deviation of the rewards within that prompt group.

`GRPO` plugs $A_i$ directly into a token-level clipped policy gradient objective with importance ratio $\rho_t$:

```math
\rho_t = \frac{\pi_\theta(y_t \mid x, y_{\lt t})}{\pi_{\text{old}}(y_t \mid x, y_{\lt t})}
```

```math
\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}\!\left[\min\bigl(\rho_t A_i,\ \mathrm{clip}(\rho_t, 1 - \epsilon, 1 + \epsilon)\, A_i\bigr) - \beta \left(\frac{1}{\rho_t} + \log \rho_t - 1\right)\right]
```

Two details explain why `GRPO` loses entropy rapidly here. First, Adam (`lr=1e-3`) is nearly invariant to uniform loss scaling, so dividing by $\sigma$ does not simply enlarge every step evenly. Instead, it weights low-variance groups upward relative to noisier groups and shrinks the KL penalty relative to the surrogate by a factor of $\sigma$. On 10-bit reversal at initialization, $\sigma \approx 0.14$, pulling the effective KL weight near 0.006.

Second, this implementation penalizes KL against the current batch's $\pi_{\text{old}}$ rather than a frozen initial reference policy $\pi_{\text{ref}}$. On epoch 1 of each batch, $\rho_t = 1$ identically, so clipping is inactive and the KL gradient is zero. Across steps, $\pi_{\text{old}}$ slides along with $\pi_\theta$, offering no long-range anchor back to high entropy.

`TPO` turns the exact same $A_i$ into a soft target distribution $q$ over the $G$ sampled completions and matches the current candidate distribution $p$ to it by cross-entropy:

```math
q_i = \frac{\pi_{\text{old}}(y_i \mid x)\exp(A_i / \eta)}{\sum_{j=1}^G \pi_{\text{old}}(y_j \mid x)\exp(A_j / \eta)}, \qquad p_i = \frac{\pi_\theta(y_i \mid x)}{\sum_{j=1}^G \pi_\theta(y_j \mid x)}
```

```math
\mathcal{L}_{\text{TPO}}(\theta) = -\sum_{i=1}^G q_i \log p_i, \qquad -\nabla_\theta \mathcal{L}_{\text{TPO}}(\theta) = \sum_{i=1}^G (q_i - p_i)\nabla_\theta \log \pi_\theta(y_i \mid x), \qquad \sum_{i=1}^G |q_i - p_i| \le 2
```

Because $p$ and $q$ are both probability distributions over the $G$ candidates, every completion weight $q_i - p_i$ stays inside $[-1, 1]$ and their absolute weights sum to at most 2. Better yet, each weight decays smoothly to zero as $p$ approaches $q$ across inner epochs. Both methods ran at their default hyperparameters (`lr=1e-3`, `tpo_eta=1.0`, `grpo_beta=0.04`) without per-method tuning.

The entropy plot also includes `ASPO` ([arXiv:2510.06062](https://arxiv.org/abs/2510.06062)), `R2VPO` ([arXiv:2601.03320](https://arxiv.org/abs/2601.03320)), and `DGEntropyGuard`. Two setup details matter when reading those curves. First, `ASPO` and `R2VPO` ran strictly on-policy (`delay=0`, `inner_epochs=1`), so $\rho_t = 1$ everywhere and neither off-policy ratio rule activates. Both act here as plain policy gradient controls against `DG`. Testing their ratio rules requires `delay > 0` or `inner_epochs > 1`.

Second, they take 1 Adam update per logged step while `GRPO` takes 4. Crossing 0.1 entropy at steps 107–113 actually uses fewer optimizer updates than `GRPO`'s step 53, which equals 212 Adam updates. The verified separation in these sweeps is therefore linear policy gradient (`GRPO` and plain PG) versus self-damping updates (`TPO` and `DG`). `DGEntropyGuard` barely moves final entropy (0.48 vs 0.47). Both `DrGRPO` ([arXiv:2503.20783](https://arxiv.org/abs/2503.20783)) and `DAPOLite` ([arXiv:2503.14476](https://arxiv.org/abs/2503.14476)) are also implemented in `rl_sandbox` for direct follow-up sweeps.

### 2. Off-policy lag and replay: sample age causes collapse, not buffer size

![Replay trajectories under actor lag](rl_sandbox/analysis/figures/replay.png)

Real RL systems rarely train on completely fresh completions. Adding a 4-step off-policy lag (`delay=4`) on `token_reversal` already pushes `DG` down to 0.50 test error, matching random bit guessing, with transient spikes before recovering. The plot begins at step 4 and 0.50 error after four fresh warmup steps eliminate `<sep>`.

Adding a replay buffer of capacity 5 pins every eligible batch to age 4 because `min_age = delay = 4`. With zero spread in sample age, `ReplayDG` (0.50) and `FreshDG` (0.49) match delayed `DG` closely.

Raising buffer capacity to 32 lets mean sample age grow to 16–18 steps. Both `ReplayDG` and `FreshDG` sample from the buffer using the default age-weighted priority (`--replay_priority fresh_delight`, `--replay_age_decay 0.02`). Because `ReplayDG` adds no age decay inside its loss, stale batches drive it to 1.00 error, collapsing onto wrong tokens with 0% accuracy.

Default `FreshDG` still degrades to 0.59 error (SD 0.14). Raising `--replay_age_decay` to 0.5 (`FreshDG decay0.5` in the plot) biases buffer sampling toward newer batches, cutting mean age to 7.4 steps, and shrinks stale loss weights. Together those two changes recover 0.50 error. Full age tables live in [`results_matrix.md`](rl_sandbox/analysis/results_matrix.md#3-age-weighted-replay-token_reversal-delay4).

### 3. Noisy rewards turn surprise weighting against itself

![False-positive reward-noise learning curves](rl_sandbox/analysis/figures/reward_noise.png)

Delightful Policy Gradient (`DG`) gates each token's advantage by how surprising the sampled token was under the current policy:

```math
g_t = \mathrm{sigmoid}\!\left(\frac{A_t \cdot \bigl(-\log \pi_\theta(y_t \mid x, y_{\lt t})\bigr)}{\eta}\right), \qquad b_t = \sum_a \pi_\theta(a \mid x, y_{\lt t})^2
```

In ungrouped `DG`, the advantage $A_t = r - b_t$ subtracts that per-token baseline rather than a group mean. Because token surprisal is always non-negative, unlikely successes push the gate toward 1 and receive full credit, while unlikely failures push the gate toward 0.

That asymmetry backfires under false-positive verifier noise. In the `false_positive_rare_token` sweep, 20% of wrong completions that emit `<sep>` receive a fake reward of 1, turning rare mistakes into high-surprisal wins.

Every noise defense trades accuracy against policy entropy, so error must be read beside entropy. `rl_sandbox` injects reward standard deviation $\sigma$ at three places inside `DG`: subtracting it inside the sigmoid gate (`UncertaintyDG`), dividing the advantage by $1 + c \sigma$ with default $c = 1$ (`RewardVarianceDG`), or hard-dropping batches above a cutoff (`FilteredDG`). `UncertaintyDG` (0.40 error, 1.01 entropy) and `RewardVarianceDG` (0.39, 0.79) keep entropy near `DG` (0.38, 0.96) at a small accuracy cost. `ASPO` and `R2VPO` again run strictly on-policy as plain policy gradient controls, edging slightly lower in error (0.37–0.38) while draining entropy to 0.15–0.18.

`FilteredDG` shows how easily a coarse noise estimate confounds an ablation. Without prompt groups, $\sigma$ falls back to the batch-wide reward standard deviation. For any rewards in $[0, 1]$, Popoviciu's inequality bounds $\sigma \le 0.5$. The default cutoff 0.5 therefore passes 100% of batches and reproduces `DG` to four decimal places (0.3778 error, 0.9599 entropy). Dropping the cutoff to 0.2 discards almost every batch and pushes error to 0.65 (SD 0.13).

### 4. Partially scored sequences and supervised correction on sparse chains

| Partially scored sequences (`masked_reversal`) | Supervised correction (`chain_reversal`) |
| --- | --- |
| ![Masked-reversal scored and unscored trajectories](rl_sandbox/analysis/figures/partial_credit.png) | ![Reward-chain dense correction trajectories](rl_sandbox/analysis/figures/dense_correction.png) |

On `masked_reversal`, reward scores only the last 5 of 10 output tokens. Per-prefix `TPOToken` drives scored error to 0.00 by step 80 while leaving unscored positions at 0.49, random bit guessing.

Do not read that lead over supervised `CE` (0.27) as a matched sample-efficiency win. `TPOToken` evaluates $96 \times 10 \times 8$ next-token candidates per step against exact token labels over 4 inner epochs, taking 1,200 Adam updates versus 300 for `CE`, while concentrating all reward signal on the 5 scored positions. Because unscored candidate rewards are identically 0 for `TPOToken` and `GRPOToken`, both receive zero reward signal on the prefix and only anchor back toward $\pi_{\text{old}}$ across inner epochs.

`DGToken` trims scored error from 0.33 (`DG`) to 0.29 yet worsens unscored prefix error from 0.47 to 0.63. The cause sits in `DGTokenCreditLoss`, which zeroes the baseline on unscored positions while keeping future scored return-to-go ($\ge 0$) intact. Whenever the suffix earns reward, every unscored prefix token gets a strictly non-negative, uncentered advantage. `TEMPO` ([arXiv:2509.18314](https://arxiv.org/abs/2509.18314)) exits early on all three seeds after 10 consecutive batches lose within-group reward variance. Full details live in [`results_matrix.md`](rl_sandbox/analysis/results_matrix.md#5-partially-scored-sequences-masked_reversal).

When sparse rewards stall learning altogether, as on `chain_reversal` where even supervised `CE` sits near 0.99 exact-match error at step 300, extending training to 1500 steps separates the methods. Two repo-local exact-label prototypes reach zero error ahead of supervised `CE`: `SelfDistillDG` at step 467 and `SCOPELite` at step 533, versus step 733 for `CE`. Both use ground-truth labels as an error-free corrector and train on model-generated prefixes rather than teacher-forced prefixes, cutting exposure bias. Replacing exact labels with a fallible teacher reopens the distillation failure modes studied in [`opd_sandbox/`](opd_sandbox/).

## Where the other five packages take over

Each limit reached in `rl_sandbox` motivates one companion sandbox in this repository:

- **When does binary RL have a learning signal at all?** Group-based RL gets zero gradient whenever all completions for a prompt fail or all succeed. [`learnability_sandbox/`](learnability_sandbox/) studies that pass-rate boundary with an exact tabular task and empirical analyses of released chess checkpoints and `pass@k` curves, tracking how pretraining, mid-training, SFT, and multi-turn environment rules shape what RL can learn.
- **What breaks when dense feedback comes from a teacher distribution?** [`opd_sandbox/`](opd_sandbox/) isolates on-policy distillation on short reversal tasks with a controlled teacher, measuring gradient variance across sequence lengths, unnormalized top-k truncation collapse, warmup thresholds, and teacher temperature.
- **How do you learn from an answer-conditioned teacher without shocking the student?** [`pedagogy_sandbox/`](pedagogy_sandbox/) implements Pedagogical RL on a modular-arithmetic toy. A teacher that sees the answer trains with GRPO to write completions that are both correct and plausible under the frozen student, and the student trains on them via gated imitation.
- **What if test-time search picks from a pool across multiple objectives?** [`vpo_sandbox/`](vpo_sandbox/) implements Vector Policy Optimization on a two-objective Pareto bandit, training policies to emit a diverse set of completions scored across random objective weights instead of collapsing onto one compromise answer.
- **What if a real LM calls sub-agents recursively inside a Python REPL?** [`rlm_grpo/`](rlm_grpo/) trains 0.5–0.6B causal LMs with GRPO over dynamic multi-turn tool-use trees where a root coordinator spawns child workers on individual documents.

## Two predictions worth testing at larger scale

These small-scale findings suggest two falsifiable tests on 1B-class models.

First, scale pulls on `TPO`'s lead over `GRPO` in opposite directions. A stronger base policy puts mass on fewer plausible completions, giving `TPO`'s soft target less spread to work with. At the same time, richer rewards such as multi-criterion judges or step verifiers add finer gradations for `TPO`'s target to match. A matched-rollout, matched-epoch comparison at 1B scale would show which force wins once base competence is high.

Second, if `GRPO`'s fast entropy collapse at scale is driven primarily by $1/\sigma$ reward standardization rather than clipping width, those two levers should separate cleanly. Holding $\epsilon$ fixed while dropping $1/\sigma$ (`DrGRPO`) should slow entropy decay across model sizes, whereas keeping $1/\sigma$ and tightening $\epsilon$ should have a much smaller effect. If tightening $\epsilon$ slows collapse just as much at scale, multi-epoch ratio drift plays a larger role than this toy captures.

## Quick start and verification

Install the base repository, which includes `python-chess` and covers `rl_sandbox`, `vpo_sandbox`, `pedagogy_sandbox`, `opd_sandbox`, and the analytical and chess-puzzle modules of `learnability_sandbox`:

```bash
pip install -e .
```

Optional extras add model-heavy dependencies:

- `pip install -e ".[lm-bandit]"` for the Hugging Face causal-LM bandit task in `rl_sandbox`
- `pip install -e ".[rlm]"` for [`rlm_grpo/`](rlm_grpo/)
- `pip install -e ".[chess-paper]"` for loading released chess checkpoints and fitting `pass@k` histograms in `learnability_sandbox` (`transformers` and `scipy`)

Representative runs across the five toy packages:

```bash
python -m rl_sandbox.train --task token_reversal --method TPO \
  --batch_size 96 --group_size 8 --inner_epochs 4 \
  --num_steps 300 --eval_every 20 --num_seeds 3

python -m vpo_sandbox.train --method VPOGRPO \
  --batch_size 128 --group_size 8 --num_candidates 3 \
  --num_steps 500 --eval_every 20 --num_seeds 3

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

To regenerate the six `rl_sandbox` figures after running the sweeps in [`rl_sandbox/analysis/sweep_manifest.md`](rl_sandbox/analysis/sweep_manifest.md):

```bash
python rl_sandbox/analysis/plot_evidence.py
```

Every method in `rl_sandbox` keeps the core update rule, advantage formula, and normalization of its published paper while omitting distributed rollout workers, learned value networks, and serving stacks. Invalid configurations, such as `MaxRL` on continuous rewards or `LogGrowth` on sequences, raise an error instead of running silently. Exact scope notes live in [`rl_sandbox/analysis/implementation_scope.md`](rl_sandbox/analysis/implementation_scope.md). `vpo_sandbox`, `pedagogy_sandbox`, and `rlm_grpo` document their algorithms and interfaces without multi-seed sweep tables yet, while `opd_sandbox` and `learnability_sandbox` carry their empirical analyses inside their own folders.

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
