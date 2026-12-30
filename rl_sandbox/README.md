# rl_sandbox

The core PyTorch sandbox for scalar-reward policy gradient methods. Models and tasks stay small enough that gradients, importance ratios $\rho_t = \pi_\theta / \pi_{\text{old}}$, advantage gates, and entropy drops can be inspected step by step on one GPU.

Headline takeaways live in the [repository README](../README.md). Complete tables live in [`analysis/results_matrix.md`](analysis/results_matrix.md), exact commands live in [`analysis/sweep_manifest.md`](analysis/sweep_manifest.md), and per-method scope notes live in [`analysis/implementation_scope.md`](analysis/implementation_scope.md).

## Tasks and default baselines

Each task isolates one failure mode cleanly. By default, the sequence tasks train a two-layer `CausalTransformer` (`d_model=64`, `nhead=2`, `num_layers=2`) over `seq_len=10`. The vocabulary has `vocab_size=2` content bits plus a separator token (`<sep>`), giving 3 output tokens per step. That sets maximum entropy to $\ln 3 \approx 1.10$, uniform random error to 0.67, and random guessing among `0` and `1` to 0.50.

- `mnist`: one-step contextual bandit over 10 classes (`MLP`, `hidden=50`). Removing sequence length isolates sample weighting and off-policy lag.
- `token_reversal`: autoregressive string reversal (`[input, <sep>, reversed]`) with fractional per-token reward by default, or exact-match via `--binary_reward true`. Default task for the on-policy, entropy, replay, and reward-noise sweeps.
- `masked_reversal`: `token_reversal` where reward scores only the last `score_len` tokens (default 5 of 10), logging both scored and unscored token error.
- `chain_reversal`: reversal scored by a three-checkpoint reward averaging first-half exactness, second-half exactness, and full-sequence exactness. Evaluation reports full-sequence exact-match `test_error` alongside `chain_reward`.
- `chain_arithmetic`: copies the input prefix and outputs the modular sum as the final token, using a three-checkpoint reward (prefix copy, final answer, full sequence).
- `format_answer`: emits an answer tag, the modular sum of the first two tokens, and any copied suffix tokens (`vocab_size + 2` actions), averaging tag, answer, and full-sequence exactness.
- `lm_bandit`: next-token prediction on WikiText-2 with any Hugging Face causal LM (`distilgpt2` by default), running the same trainer on a pretrained language model.

## Method families

Methods are organized by the training choice they isolate. For every grouped method (`group_size > 1`), `sample_batch` filters out prompt groups with zero reward variance automatically. The trainer stops early if 10 consecutive batches produce no mixed-reward groups.

| Family | Methods | What the family isolates |
| --- | --- | --- |
| Reference baselines | `CE`, `REINFORCE`, `PG`, `TrajPG` | Performance bounds: supervised cross-entropy (teacher-forced on ground-truth prefixes for sequences), uncorrected REINFORCE, per-token importance-weighted policy gradient, and exact trajectory-level importance weighting on short sequences. |
| RLVR baselines | `GRPO`, `DrGRPO`, `DAPOLite` | Group-relative clipped objectives (`GRPO`, [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)) separating $1/\sigma$ reward standardization (`DrGRPO`, [arXiv:2503.20783](https://arxiv.org/abs/2503.20783)) and asymmetric clipping without a KL penalty (`DAPOLite`, [arXiv:2503.14476](https://arxiv.org/abs/2503.14476), also aliased as `DAPO`). |
| Soft-target methods | `TPO`, `TPONoAnchor`, `GroupPG`, `TPOFullAction`, `TPOToken`, `GRPOToken` | Fitting a soft target distribution over sampled completions (`TPO`, [arXiv:2604.06159](https://arxiv.org/abs/2604.06159) / [`JeanKaddour/tpo`](https://github.com/JeanKaddour/tpo)), plus ablations dropping the $\pi_{\text{old}}$ anchor (`TPONoAnchor`), reverting to scalar weights (`GroupPG`), or scoring per-prefix next-token candidates (`TPOToken`, `GRPOToken`). |
| Surprise-gated PG | `DG`, `Kondo`, `DGToken` | Delightful Policy Gradient ([arXiv:2603.14608](https://arxiv.org/abs/2603.14608)) scales each advantage by a sigmoid gate of advantage times token surprisal, giving surprising successes full weight and damping surprising failures. `Kondo` ([arXiv:2603.20526](https://arxiv.org/abs/2603.20526)) pre-screens samples stochastically before the learner forward pass. `DGToken` uses per-token return-to-go rewards. |
| Prefix trees & mirror descent | `TEMPO`, `MaxRL`, `LogGrowth`, `PMDMean` | Alternative advantage and update rules: prefix-tree TD without a critic (`TEMPO`, [arXiv:2509.18314](https://arxiv.org/abs/2509.18314)), group-mean normalization for binary rewards (`MaxRL`, [arXiv:2602.02710](https://arxiv.org/abs/2602.02710)), inverse-propensity weighting on binary bandits (`LogGrowth`), and mean-reward policy mirror descent (`PMDMean`, [arXiv:2501.12599](https://arxiv.org/abs/2501.12599)). |
| Age-weighted replay | `ReplayDG`, `FreshDG` | Batch-level replay buffers testing how sample age degrades off-policy updates and whether exponential age decay stabilizes training. |
| Noisy-reward defenses | `UncertaintyDG`, `FilteredDG`, `RewardVarianceDG` | Three ways to inject reward standard deviation $\sigma$ into `DG`: subtracting it inside the gate (`UncertaintyDG`), dividing the advantage by $1 + c \sigma$ (`RewardVarianceDG`), or dropping batches above a cutoff (`FilteredDG`). |
| Ratio handling & entropy guard | `ASPO`, `R2VPO`, `DGEntropyGuard` | `ASPO` ([arXiv:2510.06062](https://arxiv.org/abs/2510.06062)) flips the importance ratio on positive-advantage tokens with one-sided clipping. `R2VPO` ([arXiv:2601.03320](https://arxiv.org/abs/2601.03320)) replaces hard clipping with a quadratic ratio-variance penalty. Both need off-policy lag (`delay > 0` or `inner_epochs > 1`) to differ from plain policy gradient. `DGEntropyGuard` wraps `DG` to downweight positive updates on already high-probability tokens. |
| Supervised correction | `SelfDistillDG`, `SCOPELite` | Toy supervised-correction methods on model-generated rollouts. `SelfDistillDG` computes token-level `DG` and gate-weighted cross-entropy directly from exact labels. `SCOPELite` pairs trajectory `DG` with cross-entropy starting at the first wrong token. |

### Why DG rotates batch gradients

For any single sample, `DG`'s sigmoid gate is a positive scalar in $(0, 1)$, so it only rescales that sample's policy gradient. Across a batch, however, the gate depends on token surprisal and responds asymmetrically to positive versus negative advantages. That relative reweighting rotates the summed batch gradient away from plain `PG`. [`oracle_fit.py`](oracle_fit.py) checks that alignment directly by taking the dot product of per-sample gradients with the supervised `CE` gradient along a `REINFORCE` run.

## Experiment map

The first six rows match the section order of [`analysis/results_matrix.md`](analysis/results_matrix.md) and [`analysis/sweep_manifest.md`](analysis/sweep_manifest.md). The final row runs the standalone `oracle_fit` diagnostic.

| Question | Methods | Task and setup | Metrics to read together |
| --- | --- | --- | --- |
| How do soft targets over completions compare with clipped GRPO at matched rollouts? | `DG`, `GRPO`, `TPO` (plus `DrGRPO`, `DAPOLite`) | `token_reversal --batch_size 96 --group_size 8 --inner_epochs 4` | `test_error`, `mixed_group_rate`, `ratio_mean`, `entropy` |
| When and why does policy entropy collapse? | `DG`, `DGEntropyGuard`, `ASPO`, `R2VPO`, `GRPO`, `TPO` | `token_reversal --entropy_diagnostics true` | `test_error`, `entropy`, `batch_delta_entropy`, `entropy_drop_pos_adv` |
| How does sample age break replay under off-policy lag? | `DG`, `ReplayDG`, `FreshDG` | `token_reversal --delay 4`, capacity 5 vs 32, age decay 0.02 vs 0.5 | `test_error`, `replay_age`, `replay_priority`, `batch_age` |
| How do noise defenses trade accuracy against entropy? | `DG`, `UncertaintyDG`, `FilteredDG`, `RewardVarianceDG`, `ASPO`, `R2VPO` | `token_reversal --reward_noise 0.2 --reward_noise_mode false_positive_rare_token` | `test_error`, `entropy`, `gate_mean`, `uncertainty_mean` |
| What can token-level credit fix on partially scored sequences? | `CE`, `DG`, `DGToken`, `TEMPO`, `TPOToken`, `GRPOToken` | `masked_reversal` (`score_len=5` of 10) | `test_error`, `test_error_unscored`, `mixed_group_rate` |
| How much does exact-label correction speed up sparse chains? | `CE`, `SelfDistillDG`, `SCOPELite` | `chain_reversal` (1500 steps; also `chain_arithmetic`, `format_answer`) | `test_error`, `chain_reward`, `distill_loss`, `correction_loss` |
| Do `delight` and `DG`'s gate correlate with oracle-aligned per-sample gradients? | `REINFORCE` trajectory (diagnostic) | `oracle_fit --task mnist --train_steps 0,100,200` | `oracle_proj` (dot product with `CE` gradient) vs `delight` and `gate` |

## Quick runs

```bash
pip install -e .              # base sandbox
pip install -e ".[lm-bandit]" # add for the lm_bandit task

python -m rl_sandbox.train --method DG --delay 30
python -m rl_sandbox.train --task mnist --method TPOFullAction
python -m rl_sandbox.train --task token_reversal --method GRPO --batch_size 96 --group_size 8 --inner_epochs 4
python -m rl_sandbox.train --task token_reversal --method TPO --batch_size 96 --group_size 8 --inner_epochs 4
python -m rl_sandbox.train --task token_reversal --method TPOToken --batch_size 96 --group_size 8 --inner_epochs 4
python -m rl_sandbox.train --task token_reversal --method DAPOLite --batch_size 96 --group_size 8 --inner_epochs 4
python -m rl_sandbox.train --task token_reversal --method FreshDG --delay 4 --replay_capacity 5
python -m rl_sandbox.train --task chain_reversal --method SelfDistillDG
python -m rl_sandbox.train --task chain_arithmetic --method DG --seq_len 3 --vocab_size 5
python -m rl_sandbox.train --task format_answer --method DG --seq_len 3 --vocab_size 5
python -m rl_sandbox.train --task lm_bandit --method DG --model_name distilgpt2 --batch_size 16 --lr 5e-5
python -m rl_sandbox.train --sweep true
python -m rl_sandbox.plot results.csv
python -m rl_sandbox.oracle_fit --task mnist --train_steps 0,100,200
```
