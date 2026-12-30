# Top-k cold start with warmup

Cold-start student-top-k stalls at uniform entropy because omitted target tokens disappear from the loss while kept wrong tokens push probability out of $S_k$ ([`topk_stability.md`](topk_stability.md)). The natural remedy is to warm up with exact full-vocabulary reverse KL before turning on truncation. Here we test a 100-step full-vocab warmup inside a 300-step run on the same 9-token `reversal` task:

- `full_vocab_rkl`: exact full-vocab reverse KL for all 300 steps.
- `cold_topk_k{1,2,4}`: student-top-k reverse KL from step 0.
- `warm_topk_k{1,2,4}`: full-vocab reverse KL for steps 0–99, then student-top-k for steps 100–299.

## Switching at step 100 undoes the warmup

By step 100, all warm runs share identical weights through warmup and have moved well off random initialization. Test error has dropped from 0.88 to 0.6243, top-1 agreement stands near 0.37, and sampled reward sits near 0.29. Switching to top-k at step 100 does not hold those gains. Every warm arm slides backward right after the switch:

| Variant | Step 100 test error | Step 120 test error | Step 280 test error |
| --- | ---: | ---: | ---: |
| `full_vocab_rkl` | 0.6243 | 0.5978 | 0.0574 |
| `warm_topk_k1` | 0.6243 | 0.7060 | 0.8079 |
| `warm_topk_k2` | 0.6243 | 0.6983 | 0.7575 |
| `warm_topk_k4` | 0.6243 | 0.6306 | 0.7118 |

Within 20 steps of switching, $k = 1$ and $k = 2$ lose 7 to 8 percentage points of accuracy and drift back toward uniform entropy (2.197). Even $k = 4$ climbs from 0.6243 to 0.7118 by step 280 (0.6963 at step 300), while `full_vocab_rkl` finishes at 0.0010.

Full step-300 greedy evaluation (`mean (sample SD)` across three seeds). Step-280 diagnostics below are the last logged training step because step 300 evaluates without a training forward pass:

| Variant | Test error | Entropy |
| --- | ---: | ---: |
| `full_vocab_rkl` | 0.0010 (0.0012) | 0.0608 (0.0227) |
| `cold_topk_k1` | 0.8670 (0.0136) | 2.1971 (0.0001) |
| `cold_topk_k2` | 0.8666 (0.0190) | 2.1972 (0.0001) |
| `cold_topk_k4` | 0.8448 (0.0230) | 2.1972 (0.0000) |
| `warm_topk_k1` | 0.7981 (0.0166) | 2.1969 (0.0001) |
| `warm_topk_k2` | 0.7749 (0.0440) | 2.1971 (0.0001) |
| `warm_topk_k4` | 0.6963 (0.0166) | 1.9873 (0.0185) |

Step-280 behavioral diagnostics (`Overlap@4` remains tie-limited near 0.53 on the smoothed one-hot teacher):

| Variant | Reverse KL | Top-1 agreement | Overlap@4 | Reward |
| --- | ---: | ---: | ---: | ---: |
| `full_vocab_rkl` | 0.6645 (0.5742) | 0.9355 (0.0609) | 0.5415 (0.0299) | 0.8971 (0.0827) |
| `cold_topk_k1` | 5.7899 (0.0014) | 0.1432 (0.0158) | 0.4508 (0.0456) | 0.1094 (0.0220) |
| `cold_topk_k2` | 5.7906 (0.0006) | 0.1491 (0.0079) | 0.4316 (0.0220) | 0.1107 (0.0209) |
| `cold_topk_k4` | 5.7904 (0.0002) | 0.1549 (0.0041) | 0.4740 (0.0421) | 0.1100 (0.0214) |
| `warm_topk_k1` | 5.7837 (0.0013) | 0.1940 (0.0502) | 0.5099 (0.0698) | 0.1107 (0.0209) |
| `warm_topk_k2` | 5.7832 (0.0025) | 0.2389 (0.0127) | 0.4468 (0.0630) | 0.1113 (0.0220) |
| `warm_topk_k4` | 5.1169 (0.0304) | 0.2747 (0.0285) | 0.5535 (0.0249) | 0.2083 (0.0108) |

## Why a short warmup still regresses after switching

At 0.37 top-1 agreement, $\pi_\theta$ has only begun separating right tokens from wrong ones. On many positions the target still falls outside $S_k$, and on the rest the kept wrong tokens still carry large positive $\log(\pi_\theta / \pi_{\text{teacher}}) + 1$ weights from [`topk_stability.md`](topk_stability.md). The instant unnormalized truncation turns on, downward push on kept wrong tokens drains probability out of $S_k$ faster than partial target hits can hold it, washing out the progress warmup had built.

That leaves two concrete questions: how much warmup is needed before switching stops hurting, and which pre-switch metric predicts safe switching? [`topk_warmup_sweep.md`](topk_warmup_sweep.md) sweeps warmup duration across both mild ($k = 8$) and aggressive ($k = 4$) truncation to locate that threshold.

## Reproduction

Runs from the repository root in about 106 seconds locally, writing `opd_sandbox/analysis/results/topk_cold_start.csv`, `topk_cold_start.png`, and per-variant CSVs:

```bash
python -m opd_sandbox.experiments.topk_cold_start \
  --top_ks 1,2,4 \
  --num_steps 300 \
  --warmup_steps 100 \
  --eval_every 20 \
  --batch_size 64 \
  --num_seeds 3 \
  --vocab_size 8 \
  --seq_len 8 \
  --overlap_k 4 \
  --output_dir opd_sandbox/analysis/results
```
