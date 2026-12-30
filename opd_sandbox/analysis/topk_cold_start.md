# Top-k cold start with warmup

Cold-start student-top-$k$ fails because an unaligned student cannot break symmetry once omitted target tokens disappear from the gradient ([`topk_stability.md`](topk_stability.md)). The natural remedy is a brief full-vocabulary warmup to seed support overlap before engaging truncation. Here we test that hypothesis with a 100-step warmup probe over a 300-step run:

- `full_vocab_rkl`: exact full-vocabulary reverse KL for all 300 steps.
- `cold_topk_k{1,2,4}`: student-top-$k$ reverse KL from step 0.
- `warm_topk_k{1,2,4}`: full-vocabulary reverse KL for 100 steps, then student-top-$k$ for steps 100–300.

## Reproduction

Run from the repository root (about 106 seconds locally; writes `opd_sandbox/analysis/results/topk_cold_start.csv`, `opd_sandbox/analysis/results/topk_cold_start.png`, and per-variant CSVs):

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

## Results

All values are mean (sample SD) across three seeds.

Final greedy evaluation at step 300:

| Variant | Test error | Entropy |
| --- | ---: | ---: |
| `full_vocab_rkl` | 0.0010 (0.0012) | 0.0608 (0.0227) |
| `cold_topk_k1` | 0.8670 (0.0136) | 2.1971 (0.0001) |
| `cold_topk_k2` | 0.8666 (0.0190) | 2.1972 (0.0001) |
| `cold_topk_k4` | 0.8448 (0.0230) | 2.1972 (0.0000) |
| `warm_topk_k1` | 0.7981 (0.0166) | 2.1969 (0.0001) |
| `warm_topk_k2` | 0.7749 (0.0440) | 2.1971 (0.0001) |
| `warm_topk_k4` | 0.6963 (0.0166) | 1.9873 (0.0185) |

Step-280 behavioral diagnostics (`Overlap@4` remains tie-sensitive on the smoothed one-hot teacher):

| Variant | Reverse KL | Top-1 agreement | Overlap@4 | Reward |
| --- | ---: | ---: | ---: | ---: |
| `full_vocab_rkl` | 0.6645 (0.5742) | 0.9355 (0.0609) | 0.5415 (0.0299) | 0.8971 (0.0827) |
| `cold_topk_k1` | 5.7899 (0.0014) | 0.1432 (0.0158) | 0.4508 (0.0456) | 0.1094 (0.0220) |
| `cold_topk_k2` | 5.7906 (0.0006) | 0.1491 (0.0079) | 0.4316 (0.0220) | 0.1107 (0.0209) |
| `cold_topk_k4` | 5.7904 (0.0002) | 0.1549 (0.0041) | 0.4740 (0.0421) | 0.1100 (0.0214) |
| `warm_topk_k1` | 5.7837 (0.0013) | 0.1940 (0.0502) | 0.5099 (0.0698) | 0.1107 (0.0209) |
| `warm_topk_k2` | 5.7832 (0.0025) | 0.2389 (0.0127) | 0.4468 (0.0630) | 0.1113 (0.0220) |
| `warm_topk_k4` | 5.1169 (0.0304) | 0.2747 (0.0285) | 0.5535 (0.0249) | 0.2083 (0.0108) |

Tracking test error right across the step-100 switch exposes the real dynamics (all warm arms share identical weights through step 100):

| Variant | Step 100 test error | Step 120 test error | Step 280 test error |
| --- | ---: | ---: | ---: |
| `full_vocab_rkl` | 0.6243 | 0.5978 | 0.0574 |
| `warm_topk_k1` | 0.6243 | 0.7060 | 0.8079 |
| `warm_topk_k2` | 0.6243 | 0.6983 | 0.7575 |
| `warm_topk_k4` | 0.6243 | 0.6306 | 0.7118 |

## Switching too early actively erases warmup

By step 100, full-vocabulary reverse KL has clearly moved the student off random initialization: test error has dropped to 0.6243, top-1 agreement stands near 0.37, and sampled reward near 0.29. One might expect an early switch to top-$k$ merely to slow further progress. Instead, every warm arm *regresses*. Within 20 steps of switching, $k=1$ and $k=2$ lose 7 to 8 points of accuracy, eventually climbing to 0.76–0.81 error as entropy returns to uniform (2.197). Even $k=4$ slides from 0.6243 back to 0.7118 while `full_vocab_rkl` drives error to 0.0010.

The gradient asymmetry from [`topk_stability.md`](topk_stability.md) explains why the switch is actively destructive rather than merely neutral. At 0.37 top-1 agreement, the student's top-$k$ set still omits the target token on many prefixes, and on the remaining prefixes retained wrong tokens still carry large positive $\log \pi_{\text{student}} - \log \pi_{\text{teacher}} + 1$ weights. The instant truncation turns on, downward pressure on retained wrong tokens pushes probability out of $S_k$ faster than the partial target hits can anchor it, washing out the asymmetry warmup had just built.

A brief warmup therefore does not make student-top-$k$ safe on its own. Locating the threshold where switching stops eroding progress, and identifying which switch-time diagnostic actually predicts it, requires sweeping `warmup_steps` across truncation widths in [`topk_warmup_sweep.md`](topk_warmup_sweep.md).
