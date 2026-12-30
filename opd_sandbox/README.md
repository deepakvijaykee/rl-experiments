# opd_sandbox

A small PyTorch sandbox for testing how on-policy distillation behaves when you change one design choice at a time.

When sparse rewards stall RL ([`learnability_sandbox/`](../learnability_sandbox/)) or when token-level feedback looks attractive ([`rl_sandbox/`](../rl_sandbox/)), on-policy distillation offers a direct alternative (GKD, [arXiv:2306.13649](https://arxiv.org/abs/2306.13649); MiniLLM, [arXiv:2306.08543](https://arxiv.org/abs/2306.08543)). You sample completions from the trainable student policy $\pi_\theta$, then query a teacher distribution $\pi_{\text{teacher}}$ for token-level reverse KL $D_{\text{KL}}(\pi_\theta \Vert \pi_{\text{teacher}})$ on the states $\pi_\theta$ actually visits. In large LLM pipelines, that recipe mixes gradient-estimator choice, top-k truncation, warmup schedules, teacher temperature, and teacher errors all at once.

Here we hold $\pi_{\text{teacher}}$ fixed as a known full-support distribution on a tiny causal transformer reversing short strings (`[x_1 ... x_L, <sep>, y_1 ... y_L]`). One vocabulary detail matters later: `<sep>` sits inside the output softmax even though it is never a valid target, so `vocab_size=8` gives 9 output tokens (`0..7` plus `<sep>`). Default `opd_sandbox.train` and `variance_microscope.py` use `vocab_size=2`, while the four top-k experiments use `vocab_size=8` and `seq_len=8`. `tasks.py` also includes `format_answer`, which pairs an answer tag with a modular sum and suffix copy.

Across the truncated experiments, `OPDTopKReverseKL` deliberately sums *unnormalized* reverse-KL terms over the top-k token set $S_k$ without renormalizing. Dropping tokens outside $S_k$ breaks the sum-to-1 probability constraint that makes full-vocabulary reverse KL a proper divergence, letting probability mass leak onto excluded tokens. Keeping the sum unnormalized makes that leakage directly visible. It also separates this diagnostic objective from production pipelines that renormalize over $S_k$, merge excluded mass into a single tail bucket, or use sampled-token policy gradient (`OPDPG`).

## Five experiments in causal order

Each script under `experiments/` tests the failure mode surfaced by the one before it:

1. **Does the gradient estimator survive longer sequences?** ([`variance_microscope.py`](experiments/variance_microscope.py) | [full analysis](analysis/variance_microscope.md))
   Freezing a random policy across horizons 4 to 64 shows that summing future reverse-KL rewards (`sequence_pg`) makes gradient variance grow nearly cubically ($T^{2.77}$), reaching $1.28 \times 10^7$ times the noise of exact reverse KL at $T = 64$. That blowup happens because per-token reverse-KL rewards have a strongly negative mean. Using one-step ($\gamma = 0$) rewards keeps `token_pg` within 4–5× of exact reverse KL at every horizon.

2. **Can you cut vocabulary cost with student top-k from scratch?** ([`topk_stability.py`](experiments/topk_stability.py) | [full analysis](analysis/topk_stability.md))
   Exact full-vocab reverse KL solves 9-token `reversal` (0.0045 error), yet unnormalized student-top-k for $k = 1, 2, 4$ locks every run at uniform entropy ($\ln 9 \approx 2.1972$). Retained wrong tokens carry strong positive weights (+7.8 vs -1.2 on the target) and push probability straight out of $S_k$ back toward uniform.

3. **Does a 100-step full-vocab warmup get past the cold start?** ([`topk_cold_start.py`](experiments/topk_cold_start.py) | [full analysis](analysis/topk_cold_start.md))
   Switching to top-k at step 100, after error has fallen to 0.62 and top-1 agreement reached 0.37, reverses the warmup instead of continuing it. Every arm loses 7–8 accuracy points within 20 steps and drifts back toward uniform.

4. **When is switching safe, and what metric predicts it?** ([`topk_warmup_sweep.py`](experiments/topk_warmup_sweep.py) | [full analysis](analysis/topk_warmup_sweep.md))
   Sweeping warmup from 0 to 250 steps separates mild ($k = 8$, dropping 1 of 9 tokens) from aggressive ($k = 4$, keeping under half) truncation. Mild $k = 8$ flips around 100–150 steps, while $k = 4$ loses accuracy through step 200 and snaps to 0.0079 error only at step 250. Even capturing 0.90 of teacher probability inside the student's top-4 at step 200 still hurts error by +0.10. Safe switching requires strong top-1 agreement (0.73 at step 250), not just top-k coverage.

5. **What changes with a soft teacher and `teacher` / `intersection` top-k masks?** ([`soft_teacher_topk.py`](experiments/soft_teacher_topk.py) | [full analysis](analysis/soft_teacher_topk.md))
   Moving to `soft_reversal` exposes the exact minimum behind steps 2–5. Under a broad teacher ($\tau = 1.0$), even exact full-vocab reverse KL stalls at 0.51 error despite 100% teacher argmax accuracy, while fixed `teacher` top-4 collapses to 1.0000 error. Minimizing unnormalized reverse KL over $S_k$ pushes kept probabilities down to $\pi_{\text{teacher}}(a)/e$, dumping at least 63% of mass onto excluded tokens. At $\tau = 1.0$, the permanently excluded `<sep>` token absorbs that mass. Halving temperature to $\tau = 0.5$ pulls `<sep>` inside the teacher's top 4, stopping that collapse and flipping `teacher` and `intersection` ahead of `student` at cold start (0.66–0.68 vs 0.85).

In short, unnormalized top-k reverse KL works reliably only when three conditions hold together. You need per-token credit to control horizon variance, a student that already puts high probability on the teacher's top token before truncation begins, and a teacher sharp enough to give strong log-probability contrast without leaving a permanently excluded token to absorb leaked mass. Same-family, SFT-warmed LLM distillation meets those conditions implicitly. Violate any one of them, or omit the excluded tail from the objective, and truncated distillation stalls flat or undoes earlier progress.

## Methods and quick start

| Method | Definition |
| --- | --- |
| `OPDReverseKL` | Exact full-vocabulary reverse KL $D_{\text{KL}}(\pi_\theta \Vert \pi_{\text{teacher}})$ on completions sampled from $\pi_\theta$. |
| `OPDTopKReverseKL` | Unnormalized reverse-KL sum restricted to `student`, `teacher`, or `intersection` top-k tokens. |
| `OPDPG` | Sampled-token clipped policy gradient using per-token reverse-KL reward $\log \pi_{\text{teacher}} - \log \pi_{\text{old}}$ at each sampled token. |

Exact versus sampled on-policy distillation on `reversal` (reproduction commands for all five experiments sit at the end of each write-up in `analysis/`):

```bash
python -m opd_sandbox.train --task reversal --method OPDReverseKL \
  --batch_size 64 --num_steps 300 --eval_every 20

python -m opd_sandbox.train --task reversal --method OPDPG \
  --batch_size 64 --num_steps 300 --eval_every 20

# Three-seed comparison plot and CSVs under opd_results/
python -m opd_sandbox.compare --task reversal \
  --batch_size 64 --num_steps 300 --eval_every 20 --num_seeds 3
```
