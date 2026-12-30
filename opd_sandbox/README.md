# opd_sandbox

A controlled sandbox for dissecting on-policy distillation (OPD) mechanics on toy sequence tasks.

When online RL stalls in the cold regime ([`learnability_sandbox/`](../learnability_sandbox/)) or when sparse rewards push you toward dense token supervision ([`rl_sandbox/`](../rl_sandbox/)), on-policy distillation offers an attractive middle ground: sample prefixes from the student, then query a teacher for dense token-level reverse-KL feedback on those student-visited states. In large-model pipelines, however, OPD recipes bundle several moving parts at once: gradient-estimator choice, top-k support truncation, warmup schedules, and teacher sharpness. Failures get buried under teacher-quality and infrastructure confounds.

This package strips the problem down to a tiny causal transformer, a full-support oracle teacher, and short sequence horizons so each ingredient can be moved one at a time. Across the truncated experiments, `OPDTopKReverseKL` deliberately sums *unnormalized* reverse-KL terms over the selected support rather than renormalizing over the kept tokens. Renormalizing hides omitted teacher probability mass from the objective; leaving the sum unnormalized makes support-mismatch failures directly observable.

## Methods and tasks

| Method | Definition |
| --- | --- |
| `OPDReverseKL` | Exact full-vocabulary $\mathrm{KL}(\pi_{\text{student}} \Vert \pi_{\text{teacher}})$ on student-sampled prefixes. |
| `OPDTopKReverseKL` | Unnormalized reverse-KL sum restricted to `student`, `teacher`, or `intersection` top-k tokens. |
| `OPDPG` | Sampled-token policy gradient using reward $\log \pi_{\text{teacher}}(a \mid s) - \log \pi_{\text{old}}(a \mid s)$ inside a clipped importance-sampling surrogate. |

Three toy tasks exercise different teacher geometries: `reversal` pairs string reversal with a smoothed one-hot oracle; `soft_reversal` replaces the flat wrong-token tail with a graded teacher decaying over cyclic token distance (plus small background weight on the separator); and `format_answer` requires an answer tag, a modular sum, and copied suffix tokens to separate format compliance from answer accuracy.

## Quick runs

Basic exact-versus-sampled comparison on `reversal`:

```bash
python -m opd_sandbox.train --task reversal --method OPDReverseKL \
  --batch_size 64 --num_steps 300 --eval_every 20

python -m opd_sandbox.train --task reversal --method OPDPG \
  --batch_size 64 --num_steps 300 --eval_every 20
```

Three-seed comparison plot (`opd_results/reversal_opd_compare.png`, combined CSV, and per-method CSVs):

```bash
python -m opd_sandbox.compare --task reversal \
  --batch_size 64 --num_steps 300 --eval_every 20 --num_seeds 3
```

## Five experiments, in causal order

The five scripts under `experiments/` form a single empirical progression, each establishing a precondition for the next.

### 1. Estimator variance ([`variance_microscope.py`](experiments/variance_microscope.py) | [analysis](analysis/variance_microscope.md))

Before testing truncation or schedules, the gradient estimator itself has to survive sequence length. Freezing a random student transformer and measuring gradient-projection variance across horizons 4 to 64 separates cumulative-return `sequence_pg`, one-step `token_pg` ($\gamma = 0$), and exact `full_vocab_rkl`. Because per-token reverse-KL rewards have a nonzero negative mean, cumulative returns scale linearly with horizon and drive `sequence_pg` variance roughly cubically, reaching $1.28 \times 10^7\times$ the noise of exact reverse KL by horizon 64 while `token_pg` stays within 4–5x.

```bash
python -m opd_sandbox.experiments.variance_microscope \
  --horizons 4,8,16,32,64 --num_batches 60 --batch_size 16 --num_seeds 3 \
  --output_dir opd_sandbox/analysis/results
```

### 2. Cold-start top-k stability ([`topk_stability.py`](experiments/topk_stability.py) | [analysis](analysis/topk_stability.md))

Once per-token KL keeps variance bounded, top-k truncation looks like a free efficiency lever. Testing student-top-k ($k \in \{1, 2, 4\}$) from an unaligned random student breaks that assumption immediately: every truncated arm pins policy entropy at exact uniform ($\log 9 \approx 2.1972$). Omitted target tokens receive zero pull, while retained wrong tokens carry large positive reverse-KL weights that push probability out of the top-k and flatten the policy back toward uniform.

```bash
python -m opd_sandbox.experiments.topk_stability \
  --top_ks 1,2,4 --num_steps 300 --num_seeds 3 \
  --output_dir opd_sandbox/analysis/results
```

### 3. Partial warmup probe ([`topk_cold_start.py`](experiments/topk_cold_start.py) | [analysis](analysis/topk_cold_start.md))

If cold-start top-k fails for lack of support overlap, running 100 steps of full-vocabulary reverse KL first should help. It does not, and the failure is stronger than a plateau: switching to top-k at step 100 (when top-1 agreement is only 0.37) actively *erases* the alignment built during warmup and drives all three widths ($k=1, 2, 4$) backward toward higher error and uniform entropy.

```bash
python -m opd_sandbox.experiments.topk_cold_start \
  --top_ks 1,2,4 --num_steps 300 --warmup_steps 100 --num_seeds 3 \
  --output_dir opd_sandbox/analysis/results
```

### 4. Warmup length and truncation width ([`topk_warmup_sweep.py`](experiments/topk_warmup_sweep.py) | [analysis](analysis/topk_warmup_sweep.md))

Sweeping warmup from 0 to 250 steps across mild ($k=8$, dropping one of nine tokens) and aggressive ($k=4$, keeping under half) truncation locates the stability boundary and shows why width changes the regime qualitatively. Convergence arrives around 150–200 steps for $k=8$ (with a sharp seed-variance spike right on the transition at step 100) and only at 250 steps for $k=4$. Even capturing 0.90 of teacher mass inside the student's top-4 at step 200 still degrades after switching; stability requires strong behavioral concentration (top-1 agreement around 0.73), because reverse KL weights every action's gradient by $\pi_{\text{student}}(a)$.

```bash
python -m opd_sandbox.experiments.topk_warmup_sweep \
  --top_ks 4,8 --warmup_steps 0,50,100,150,200,250 \
  --num_steps 300 --num_seeds 3 \
  --output_dir opd_sandbox/analysis/results
```

### 5. Graded teachers and support choice ([`soft_teacher_topk.py`](experiments/soft_teacher_topk.py) | [analysis](analysis/soft_teacher_topk.md))

Replacing the sharp one-hot oracle with a graded teacher (`teacher_temperature` 1.0 and 0.5) and comparing `student`, `teacher`, and `intersection` supports completes the picture. Teacher entropy behaves as a first-order lever: even full-vocabulary reverse KL stalls at 0.51 error when the teacher is too broad (temperature 1.0), despite 100% teacher argmax accuracy. Among truncated supports, no single mask wins globally because unnormalized reverse KL over a fixed support leaks mass toward $\pi_{\text{student}}^*(a) = \pi_{\text{teacher}}(a)/e$ and pushes over 63% of probability into excluded tokens. Under the broad teacher, `teacher` and `intersection` support collapse to 1.00 error as leaked mass drains onto the permanently excluded separator token; under the sharper teacher (`temperature=0.5`), the separator enters the teacher's top 4 and `teacher`/`intersection` beat `student` support at cold start, while `student` support edges ahead again after 250 warmup steps.

```bash
python -m opd_sandbox.experiments.soft_teacher_topk \
  --top_ks 4 \
  --supports student,teacher,intersection \
  --warmup_steps 0,100,200,250 \
  --num_steps 300 --num_seeds 3 \
  --output_dir opd_sandbox/analysis/results
```

## Synthesis

Taken together, the five runs map the exact preconditions under which top-k reverse-KL OPD works reliably. Per-token credit keeps horizon variance bounded; the student must already concentrate meaningful probability mass on the teacher's preferred actions before aggressive truncation engages; and the teacher must remain sharp enough on that shared support to supply a strong directional log-probability contrast. Same-family, SFT-warmed LLM distillation pipelines satisfy these preconditions implicitly; violate any one of them and truncated OPD stalls flat or washes out prior learning.
