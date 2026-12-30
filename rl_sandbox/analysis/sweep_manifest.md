# Evidence sweep manifest

Exact commands reproducing every table in [`results_matrix.md`](results_matrix.md). Run from the repository root; the trainer uses CUDA automatically when PyTorch detects a GPU. Every sweep runs three seeds at `batch_size=96` on short toy horizons designed to isolate method orderings and failure shapes cleanly on a single GPU.

Regenerate all six figures after the sweeps finish:

```bash
python rl_sandbox/analysis/plot_evidence.py
```

## Clean influence baselines

Grouped methods use `--group_size 8 --inner_epochs 4` so `GRPO` and `TPO` share identical rollout and update budgets.

```bash
python -m rl_sandbox.train --task token_reversal --method DG --batch_size 96 --num_steps 300 --eval_every 20 --num_seeds 3 --output results/dg_token.csv
python -m rl_sandbox.train --task token_reversal --method GRPO --batch_size 96 --group_size 8 --inner_epochs 4 --num_steps 300 --eval_every 20 --num_seeds 3 --output results/grpo_token.csv
python -m rl_sandbox.train --task token_reversal --method TPO --batch_size 96 --group_size 8 --inner_epochs 4 --num_steps 300 --eval_every 20 --num_seeds 3 --output results/tpo_token.csv
```

## False-positive reward noise

Uses `--reward_noise 0.2 --reward_noise_mode false_positive_rare_token` to mimic asymmetric verifier false positives rather than symmetric zero-mean noise that averages out over batches. All three `FilteredDG` thresholds are included to expose the all-or-nothing batch cliff created by the ungrouped standard-deviation proxy. Because these commands run strictly on-policy (`delay=0`, `inner_epochs=1`), `ASPO` and `R2VPO` have ratio 1 identically and act as ungated policy-gradient baselines; add `--delay > 0` or `--inner_epochs > 1` to activate their ratio mechanisms.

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

## Dense correction on reward chains

Requires 1500 steps on `chain_reversal`: at 300 steps even supervised `CE` remains near 0.99 exact-match error, leaving no room to observe convergence speedups.

```bash
python -m rl_sandbox.train --task chain_reversal --method CE --batch_size 96 --num_steps 1500 --eval_every 50 --num_seeds 3 --output results/chain_ce_1500.csv
python -m rl_sandbox.train --task chain_reversal --method SelfDistillDG --batch_size 96 --num_steps 1500 --eval_every 50 --num_seeds 3 --output results/chain_selfdistilldg_1500.csv
python -m rl_sandbox.train --task chain_reversal --method SCOPELite --batch_size 96 --num_steps 1500 --eval_every 50 --num_seeds 3 --output results/chain_scopelite_1500.csv
```

## Freshness-aware replay

Capacity 5 at `--delay 4` creates a fixed-age control where every eligible entry is exactly 4 steps old. Capacity 32 decouples capacity from minimum delay and lets the age distribution spread so freshness decay is actually tested.

```bash
python -m rl_sandbox.train --task token_reversal --method DG --batch_size 96 --delay 4 --num_steps 300 --eval_every 20 --num_seeds 3 --output results/replay_dg_delay4.csv
python -m rl_sandbox.train --task token_reversal --method ReplayDG --batch_size 96 --delay 4 --replay_capacity 5 --num_steps 300 --eval_every 20 --num_seeds 3 --output results/replay_replaydg_cap5_delay4.csv
python -m rl_sandbox.train --task token_reversal --method FreshDG --batch_size 96 --delay 4 --replay_capacity 5 --num_steps 300 --eval_every 20 --num_seeds 3 --output results/replay_freshdg_cap5_delay4.csv
python -m rl_sandbox.train --task token_reversal --method ReplayDG --batch_size 96 --delay 4 --replay_capacity 32 --num_steps 300 --eval_every 20 --num_seeds 3 --output results/replay_replaydg_delay4.csv
python -m rl_sandbox.train --task token_reversal --method FreshDG --batch_size 96 --delay 4 --replay_capacity 32 --num_steps 300 --eval_every 20 --num_seeds 3 --output results/replay_freshdg_delay4.csv
python -m rl_sandbox.train --task token_reversal --method FreshDG --batch_size 96 --delay 4 --replay_capacity 32 --replay_age_decay 0.5 --num_steps 300 --eval_every 20 --num_seeds 3 --output results/replay_freshdg_decay05_delay4.csv
```

## Partial credit (`masked_reversal`)

Logs both scored and unscored token error so routing gains cannot be confused with signal creation. Grouped methods take `--group_size 8` and token-candidate methods also take `--inner_epochs 4`, matching the clean influence baseline.

```bash
python -m rl_sandbox.train --task masked_reversal --method CE --batch_size 96 --num_steps 300 --eval_every 20 --num_seeds 3 --output results/masked_axis_ce.csv
python -m rl_sandbox.train --task masked_reversal --method DG --batch_size 96 --num_steps 300 --eval_every 20 --num_seeds 3 --output results/masked_axis_dg.csv
python -m rl_sandbox.train --task masked_reversal --method DGToken --batch_size 96 --num_steps 300 --eval_every 20 --num_seeds 3 --output results/masked_axis_dgtoken.csv
python -m rl_sandbox.train --task masked_reversal --method TEMPO --batch_size 96 --group_size 8 --num_steps 300 --eval_every 20 --num_seeds 3 --output results/masked_axis_tempo.csv
python -m rl_sandbox.train --task masked_reversal --method TPOToken --batch_size 96 --group_size 8 --inner_epochs 4 --num_steps 300 --eval_every 20 --num_seeds 3 --output results/masked_axis_tpotoken.csv
python -m rl_sandbox.train --task masked_reversal --method GRPOToken --batch_size 96 --group_size 8 --inner_epochs 4 --num_steps 300 --eval_every 20 --num_seeds 3 --output results/masked_axis_grpotoken.csv
```

## Entropy-collapse diagnostics

Enables `--entropy_diagnostics true` to log per-step entropy changes and positive-advantage entropy drops alongside accuracy. Running 300 steps captures both early collapse (`GRPO` crosses 0.1 around step 53) and the flattened accuracy curve that follows. As in the noise sweep, `ASPO` and `R2VPO` run on-policy here (`delay=0`, `inner_epochs=1`) and reduce to ungated policy gradient.

```bash
python -m rl_sandbox.train --task token_reversal --method DG --batch_size 96 --entropy_diagnostics true --num_steps 300 --eval_every 20 --num_seeds 3 --output results/entropy_dg.csv
python -m rl_sandbox.train --task token_reversal --method DGEntropyGuard --batch_size 96 --entropy_diagnostics true --num_steps 300 --eval_every 20 --num_seeds 3 --output results/entropy_dgentropyguard.csv
python -m rl_sandbox.train --task token_reversal --method ASPO --batch_size 96 --entropy_diagnostics true --num_steps 300 --eval_every 20 --num_seeds 3 --output results/entropy_aspo.csv
python -m rl_sandbox.train --task token_reversal --method R2VPO --batch_size 96 --entropy_diagnostics true --num_steps 300 --eval_every 20 --num_seeds 3 --output results/entropy_r2vpo.csv
python -m rl_sandbox.train --task token_reversal --method GRPO --batch_size 96 --group_size 8 --inner_epochs 4 --entropy_diagnostics true --num_steps 300 --eval_every 20 --num_seeds 3 --output results/entropy_grpo.csv
python -m rl_sandbox.train --task token_reversal --method TPO --batch_size 96 --group_size 8 --inner_epochs 4 --entropy_diagnostics true --num_steps 300 --eval_every 20 --num_seeds 3 --output results/entropy_tpo.csv
```
