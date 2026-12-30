# rl_sandbox

The core PyTorch sandbox for scalar-reward RL update rules. Its tasks and models are small enough that per-step gradients, importance ratios, gates, and entropy drops stay directly inspectable on a single GPU. Headline findings and learning curves appear in the [repository README](../README.md); exact reproduction commands, full tables, and per-method scope boundaries live in [`analysis/sweep_manifest.md`](analysis/sweep_manifest.md), [`analysis/results_matrix.md`](analysis/results_matrix.md), and [`analysis/implementation_scope.md`](analysis/implementation_scope.md).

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

The last command runs [`oracle_fit.py`](oracle_fit.py), a diagnostic that computes per-sample gradients $\nabla_\theta \log \pi(a_i \mid x_i)$, projects them onto the supervised CE oracle gradient, and tests whether `delight` ($\text{advantage} \times \text{surprisal}$) and `DG`'s sigmoid gate actually correlate with oracle-aligned updates across training stages.

## Method families

Methods are organized by the experimental question each group isolates rather than by paper of origin. For every grouped method, `sample_batch` filters out zero-variance prompt groups automatically, and the trainer exits early if 10 consecutive batches produce no mixed-reward groups.

| Family | Methods | Design choice isolated |
| --- | --- | --- |
| Reference baselines | `CE`, `REINFORCE`, `PG`, `TrajPG` | Performance floors and ceilings: supervised cross-entropy oracle (teacher-forced on ground-truth prefixes for sequences), uncorrected REINFORCE, per-token importance-weighted PG, and exact trajectory-level importance weighting on short sequences. |
| RLVR baselines | `GRPO`, `DrGRPO`, `DAPOLite` | Grouped PPO-style updates separating reward-std normalization (`DrGRPO`) and asymmetric clipping without a KL penalty (`DAPOLite`; `DAPO` is an alias). |
| Candidate-target | `TPO`, `TPONoAnchor`, `GroupPG`, `TPOFullAction`, `TPOToken`, `GRPOToken` | Simplex target-matching methods and ablations that isolate old-policy anchoring (`TPONoAnchor`), scalar skill weighting (`GroupPG`), and per-prefix next-token candidates (`TPOToken`, `GRPOToken`). |
| Delight gating | `DG`, `Kondo`, `DGToken` | Delightful Policy Gradient ([arXiv:2603.14608](https://arxiv.org/abs/2603.14608)) scales advantages by $\mathrm{sigmoid}(\text{advantage} \cdot \text{surprisal} / \eta)$, amplifying surprising wins and damping surprising losses. `Kondo` ([arXiv:2603.20526](https://arxiv.org/abs/2603.20526)) applies the same gate stochastically before the learner forward pass to skip low-delight samples. `DGToken` adds per-token return-to-go credit. |
| Credit trees & geometry | `TEMPO`, `MaxRL`, `LogGrowth`, `PMDMean` | Alternative credit structures and mirror-descent updates: nonparametric prefix-tree TD (`TEMPO`, [arXiv:2509.18314](https://arxiv.org/abs/2509.18314)), group-mean normalization for binary rewards (`MaxRL`, [arXiv:2602.02710](https://arxiv.org/abs/2602.02710)), Kelly inverse-propensity weighting on binary bandits (`LogGrowth`), and mean-reward policy mirror descent in the Kimi k1.5 lineage (`PMDMean`, [arXiv:2501.12599](https://arxiv.org/abs/2501.12599)). |
| Replay & freshness | `ReplayDG`, `FreshDG` | Replay diagnostics measuring how sample staleness degrades off-policy updates and whether exponential age decay restores stability. |
| Uncertainty insertion | `UncertaintyDG`, `FilteredDG`, `RewardVarianceDG` | Three insertion points for one shared uncertainty signal (reward standard deviation): subtracting it inside the DG gate (`UncertaintyDG`), shrinking the advantage by $1 / (1 + c\,\sigma)$ (`RewardVarianceDG`), or applying a hard keep-or-drop threshold (`FilteredDG`). |
| Ratio handling & entropy guard | `ASPO`, `R2VPO`, `DGEntropyGuard` | `ASPO` ([arXiv:2510.06062](https://arxiv.org/abs/2510.06062)) flips the importance ratio on positive-advantage tokens with one-sided clipping; `R2VPO` ([arXiv:2601.03320](https://arxiv.org/abs/2601.03320)) replaces hard clipping with a quadratic ratio-variance penalty. Both require off-policy drift (`delay > 0` or `inner_epochs > 1`) to diverge from ungated PG. `DGEntropyGuard` wraps `DG` to downweight positive updates on already-high-probability actions. |
| Dense correction | `SelfDistillDG`, `SCOPELite` | Oracle-reviser toys on actor-generated prefixes. `SelfDistillDG` uses token-level label correctness for its DG gate, RL term, and gate-weighted dense CE; `SCOPELite` combines trajectory-reward DG with dense CE on the suffix starting at the first wrong token. |

## Tasks

Each task is kept minimal so one failure mode surfaces without confounding factors moving beside it:

- `mnist`: one-step contextual bandit over 10 classes. Removing the sequence horizon isolates per-sample weighting and off-policy delay cleanly.
- `token_reversal`: autoregressive string reversal with fractional or binary reward. Default task for the influence, reward-noise, replay, and entropy sweeps.
- `masked_reversal`: string reversal where reward scores only the last `score_len` tokens, exposing how per-token credit behaves across scored versus unscored autoregressive positions.
- `chain_reversal`: reversal with a three-checkpoint fractional chain reward averaging first-half exactness, second-half exactness, and full-sequence exactness.
- `chain_arithmetic`: copies operands and outputs their modular sum as the final token, using a three-checkpoint chain reward averaging prefix copy, final answer, and full-sequence exactness.
- `format_answer`: emits an answer tag, the modular sum of the first two tokens, and any copied suffix tokens, averaging format-tag, answer-token, and full-sequence exactness.
- `lm_bandit`: next-token prediction on WikiText-2 with any Hugging Face causal LM, carrying the toy trainer directly onto a pretrained language model.

## Experiment matrix

The matrix below maps the five scalar design axes from the [repository README](../README.md) (plus dense correction as the follow-up to sparse credit) onto concrete comparisons and resolving metrics.

| Question | Methods | Task and config | Key metrics |
| --- | --- | --- | --- |
| Does DG's sigmoid gate rotate the batch update relative to PG, or merely rescale it? | `PG`, `ASPO`, `R2VPO`, `DG` | `mnist`, `token_reversal` (add `--delay > 0` to activate `ASPO`/`R2VPO`) | `test_error`, `reward`, `ratio_mean`, `gate_mean` |
| How do group standardization, clipping, and candidate targets compare at fixed rollout cost? | `GRPO`, `DrGRPO`, `DAPOLite`, `TPO` | `token_reversal --batch_size 96 --group_size 8 --inner_epochs 4` | `mixed_group_rate`, `ratio_mean`, `reverse_kl_mean`, `entropy` |
| How quickly does replay fail as effective sample age outpaces policy updates? | `DG`, `ReplayDG`, `FreshDG` | `token_reversal --delay 4`, capacity 5 (fixed age) vs 32 (spread) | `replay_age`, `replay_priority`, `batch_age`, `test_error` |
| How do uncertainty heuristics and ungated PG trade accuracy against exploration under 20% noise? | `DG`, `UncertaintyDG`, `FilteredDG`, `RewardVarianceDG`, `ASPO`, `R2VPO` | `token_reversal --reward_noise 0.2 --reward_noise_mode false_positive_rare_token` | `gate_mean`, `uncertainty_mean`, `test_error`, `entropy` |
| Does per-token credit improve scored positions without damaging unscored prefixes? | `CE`, `DG`, `DGToken`, `TEMPO`, `TPOToken`, `GRPOToken` | `masked_reversal` | `test_error`, `test_error_unscored`, `mixed_group_rate` |
| Can an oracle reviser on actor-generated prefixes outpace teacher-forced CE on chain tasks? | `SelfDistillDG`, `SCOPELite`, `CE`, `DG` | `chain_reversal`, `chain_arithmetic`, `format_answer` | `chain_reward`, `correction_loss`, `distill_loss`, `test_error` |
| Where does each update lose enough entropy to stop exploring? | `DG`, `DGEntropyGuard`, `ASPO`, `R2VPO`, `GRPO`, `TPO` | sequence task with `--entropy_diagnostics true` | `batch_delta_entropy`, `cov_prob_delta_logit`, `entropy_drop_*` |

Half of the first question settles on paper before running a single step. Because `DG`'s sigmoid gate is a positive scalar in $(0, 1)$, it can only rescale the score-function direction of any individual sample. Across a batch, however, the gate depends on surprisal and responds asymmetrically to positive versus negative advantages, reweighting samples relative to one another and rotating the summed batch gradient away from plain `PG`. Logging `gate_mean` beside `test_error` catches runs where the gate hovers flat near 0.5 and `DG` silently degenerates back into scaled `PG`.
