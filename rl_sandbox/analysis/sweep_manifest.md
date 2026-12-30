# Evidence sweep manifest

Exact commands reproducing every table in [`results_matrix.md`](results_matrix.md), listed in the same order. Run from the repository root. PyTorch selects CUDA automatically when a GPU is available. Create the output directory first on a fresh clone (`mkdir -p results`), since `results/` is gitignored and `rl_sandbox/train.py` writes directly to `--output`. Every sweep runs three seeds at `batch_size=96` on default `vocab_size=2, seq_len=10` sequence tasks.

After all sweeps finish, regenerate the six figures:

```bash
python rl_sandbox/analysis/plot_evidence.py
```

## 1. Clean on-policy comparison

Grouped runs use `--group_size 8 --inner_epochs 4` so `GRPO` and `TPO` share identical rollout and update budgets.

```bash
python -m rl_sandbox.train --task token_reversal --method DG --batch_size 96 --num_steps 300 --eval_every 20 --num_seeds 3 --output results/dg_token.csv
python -m rl_sandbox.train --task token_reversal --method GRPO --batch_size 96 --group_size 8 --inner_epochs 4 --num_steps 300 --eval_every 20 --num_seeds 3 --output results/grpo_token.csv
python -m rl_sandbox.train --task token_reversal --method TPO --batch_size 96 --group_size 8 --inner_epochs 4 --num_steps 300 --eval_every 20 --num_seeds 3 --output results/tpo_token.csv
```

## 2. Entropy collapse

Enables `--entropy_diagnostics true` to log per-update entropy deltas and positive-advantage drops alongside accuracy. `GRPO` and `TPO` run 4 inner epochs per step, while the four ungrouped runs take 1 inner epoch (`ASPO` and `R2VPO` have $\rho_t = 1$ on-policy here).

```bash
python -m rl_sandbox.train --task token_reversal --method DG --batch_size 96 --entropy_diagnostics true --num_steps 300 --eval_every 20 --num_seeds 3 --output results/entropy_dg.csv
python -m rl_sandbox.train --task token_reversal --method DGEntropyGuard --batch_size 96 --entropy_diagnostics true --num_steps 300 --eval_every 20 --num_seeds 3 --output results/entropy_dgentropyguard.csv
python -m rl_sandbox.train --task token_reversal --method ASPO --batch_size 96 --entropy_diagnostics true --num_steps 300 --eval_every 20 --num_seeds 3 --output results/entropy_aspo.csv
python -m rl_sandbox.train --task token_reversal --method R2VPO --batch_size 96 --entropy_diagnostics true --num_steps 300 --eval_every 20 --num_seeds 3 --output results/entropy_r2vpo.csv
python -m rl_sandbox.train --task token_reversal --method GRPO --batch_size 96 --group_size 8 --inner_epochs 4 --entropy_diagnostics true --num_steps 300 --eval_every 20 --num_seeds 3 --output results/entropy_grpo.csv
python -m rl_sandbox.train --task token_reversal --method TPO --batch_size 96 --group_size 8 --inner_epochs 4 --entropy_diagnostics true --num_steps 300 --eval_every 20 --num_seeds 3 --output results/entropy_tpo.csv
```

## 3. Age-weighted replay

Capacity 5 at `--delay 4` pins every eligible batch to age 4. Capacity 32 opens up the age distribution so `--replay_age_decay 0.5` is tested on genuinely stale batches.

```bash
python -m rl_sandbox.train --task token_reversal --method DG --batch_size 96 --delay 4 --num_steps 300 --eval_every 20 --num_seeds 3 --output results/replay_dg_delay4.csv
python -m rl_sandbox.train --task token_reversal --method ReplayDG --batch_size 96 --delay 4 --replay_capacity 5 --num_steps 300 --eval_every 20 --num_seeds 3 --output results/replay_replaydg_cap5_delay4.csv
python -m rl_sandbox.train --task token_reversal --method FreshDG --batch_size 96 --delay 4 --replay_capacity 5 --num_steps 300 --eval_every 20 --num_seeds 3 --output results/replay_freshdg_cap5_delay4.csv
python -m rl_sandbox.train --task token_reversal --method ReplayDG --batch_size 96 --delay 4 --replay_capacity 32 --num_steps 300 --eval_every 20 --num_seeds 3 --output results/replay_replaydg_delay4.csv
python -m rl_sandbox.train --task token_reversal --method FreshDG --batch_size 96 --delay 4 --replay_capacity 32 --num_steps 300 --eval_every 20 --num_seeds 3 --output results/replay_freshdg_delay4.csv
python -m rl_sandbox.train --task token_reversal --method FreshDG --batch_size 96 --delay 4 --replay_capacity 32 --replay_age_decay 0.5 --num_steps 300 --eval_every 20 --num_seeds 3 --output results/replay_freshdg_decay05_delay4.csv
```

## 4. False-positive reward noise

Applies 20% false positives on wrong completions containing `<sep>` (`false_positive_rare_token`). All three `FilteredDG` cutoffs are included to show the batch-level $\sigma$ cliff. Add `--delay > 0` or `--inner_epochs > 1` to activate `ASPO` or `R2VPO`'s off-policy ratio rules.

```bash
python -m rl_sandbox.train --task token_reversal --method DG --batch_size 96 --reward_noise 0.2 --reward_noise_mode false_positive_rare_token --num_steps 300 --eval_every 20 --num_seeds 3 --output results/noise_dg_false_positive_rare.csv
python -m rl_sandbox.train --task token_reversal --method UncertaintyDG --batch_size 96 --reward_noise 0.2 --reward_noise_mode false_positive_rare_token --num_steps 300 --eval_every 20 --num_seeds 3 --output results/noise_uncertaintydg_false_positive_rare.csv
python -m rl_sandbox.train --task token_reversal --method FilteredDG --batch_size 96 --reward_noise 0.2 --reward_noise_mode false_positive_rare_token --num_steps 300 --eval_every 20 --num_seeds 3 --output results/noise_filtereddg_false_positive_rare.csv
python -m rl_sandbox.train --task token_reversal --method FilteredDG --batch_size 96 --reward_noise 0.2 --reward_noise_mode false_positive_rare_token --uncertainty_threshold 0.2 --num_steps 300 --eval_every 20 --num_seeds 3 --output results/noise_filtereddg_thr02_false_positive_rare.csv
python -m rl_sandbox.train --task token_reversal --method FilteredDG --batch_size 96 --reward_noise 0.2 --reward_noise_mode false_positive_rare_token --uncertainty_threshold 0.3 --num_steps 300 --eval_every 20 --num_seeds 3 --output results/noise_filtereddg_thr03_false_positive_rare.csv
python -m rl_sandbox.train --task token_reversal --method RewardVarianceDG --batch_size 96 --reward_noise 0.2 --reward_noise_mode false_positive_rare_token --num_steps 300 --eval_every 20 --num_seeds 3 --output results/noise_rewardvariancedg_false_positive_rare.csv
python -m rl_sandbox.train --task token_reversal --method ASPO --batch_size 96 --reward_noise 0.2 --reward_noise_mode false_positive_rare_token --num_steps 300 --eval_every 20 --num_seeds 3 --output results/noise_aspo_false_positive_rare.csv
python -m rl_sandbox.train --task token_reversal --method R2VPO --batch_size 96 --reward_noise 0.2 --reward_noise_mode false_positive_rare_token --num_steps 300 --eval_every 20 --num_seeds 3 --output results/noise_r2vpo_false_positive_rare.csv
```

## 5. Partially scored sequences (`masked_reversal`)

Scores only the last 5 of 10 tokens and logs both scored and unscored error.

```bash
python -m rl_sandbox.train --task masked_reversal --method CE --batch_size 96 --num_steps 300 --eval_every 20 --num_seeds 3 --output results/masked_axis_ce.csv
python -m rl_sandbox.train --task masked_reversal --method DG --batch_size 96 --num_steps 300 --eval_every 20 --num_seeds 3 --output results/masked_axis_dg.csv
python -m rl_sandbox.train --task masked_reversal --method DGToken --batch_size 96 --num_steps 300 --eval_every 20 --num_seeds 3 --output results/masked_axis_dgtoken.csv
python -m rl_sandbox.train --task masked_reversal --method TEMPO --batch_size 96 --group_size 8 --num_steps 300 --eval_every 20 --num_seeds 3 --output results/masked_axis_tempo.csv
python -m rl_sandbox.train --task masked_reversal --method TPOToken --batch_size 96 --group_size 8 --inner_epochs 4 --num_steps 300 --eval_every 20 --num_seeds 3 --output results/masked_axis_tpotoken.csv
python -m rl_sandbox.train --task masked_reversal --method GRPOToken --batch_size 96 --group_size 8 --inner_epochs 4 --num_steps 300 --eval_every 20 --num_seeds 3 --output results/masked_axis_grpotoken.csv
```

## 6. Supervised correction on sparse chains

Needs 1500 steps on `chain_reversal` because even supervised `CE` remains near 0.99 exact-match error at step 300.

```bash
python -m rl_sandbox.train --task chain_reversal --method CE --batch_size 96 --num_steps 1500 --eval_every 50 --num_seeds 3 --output results/chain_ce_1500.csv
python -m rl_sandbox.train --task chain_reversal --method SelfDistillDG --batch_size 96 --num_steps 1500 --eval_every 50 --num_seeds 3 --output results/chain_selfdistilldg_1500.csv
python -m rl_sandbox.train --task chain_reversal --method SCOPELite --batch_size 96 --num_steps 1500 --eval_every 50 --num_seeds 3 --output results/chain_scopelite_1500.csv
```
