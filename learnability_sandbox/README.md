# Policy–Environment Learnability

Sparse terminal reward trains a policy only when the current policy, the environment, and the rollout budget jointly produce contrasting outcomes. Elsewhere in this repository, [`rl_sandbox/`](../rl_sandbox/) asks how an optimizer should weight a batch once rewards arrive, while [`opd_sandbox/`](../opd_sandbox/) and [`pedagogy_sandbox/`](../pedagogy_sandbox/) ask how teacher supervision or privileged context can substitute when online RL stalls. This package works one step upstream of all of them, asking whether an on-policy batch carries a usable task direction at all and whether the policy tokens receiving credit could actually have changed the terminal outcome.

## The reward-contrast boundary

Consider a task with a unique successful path spanning $D$ uncertain decisions. If the policy chooses the right action with probability $p_t$ at decision $t$, the probability of completing the trajectory is

```math
q = \prod_{t=1}^{D} p_t
```

which reduces to $q = p^D$ when per-decision accuracy is uniform. Under any group-centered estimator drawing $K$ trajectories per prompt, all-failure and all-success groups center to zero advantage. A prompt yields a nonzero task direction only when its group contains at least one success and one failure, which occurs with probability

```math
M(q, K) = 1 - q^K - (1 - q)^K
```

This single curve partitions any task population into three regimes: a **cold** regime ($qK \ll 1$) where groups are almost always all-failure and online outcome RL sees no direction; a **contrastive** regime where successes and failures coexist inside groups and relative advantages reinforce correct actions; and a **saturated** regime ($(1 - q)K \ll 1$) where groups are almost always all-success and centered rewards vanish again.

Because $M(q, K)$ is substantial only across roughly a decade of $q$, scalar aggregates like `pass@1` conceal how trainable a checkpoint actually is. Two models with identical `pass@1` can place very different fractions of their tasks inside the contrastive window. The right state variable is therefore the task-level $q$ histogram, which we partition into fixed **shells** (explicitly set in [`transfer_shells.py`](transfer_shells.py) as **saturated** for $q \ge 0.9$, the **contrastive band** for $0.05 \le q < 0.9$, the **cold** shoulder for $10^{-3} \le q < 0.05$, and the **deep-cold** tail for $q < 10^{-3}$). Cold and deep-cold mass together form the **reservoir**: unsolved tasks that RL can still convert if they rise into the band.

A sharp simplifying assumption organizes this reservoir picture, and several results below exist to test it. Under the **diagonal approximation**, online group RL moves each task only through its own mixed groups rather than via cross-task generalization from other prompts. If off-diagonal transfer is substantial, it refills the reservoir from below at the same time as conversion drains it from above. Because those two flows cancel in aggregate `pass@1`, separating them requires tracking tail statistics over training.

### Group size under a fixed rollout budget

Splitting a fixed budget of $B$ trajectories into $B / K$ prompt groups of size $K$ yields

```math
\begin{aligned}
\text{expected successful trajectories} &= B q \\
\text{expected mixed prompt groups} &= \frac{B}{K}\, M(q, K)
\end{aligned}
```

Increasing $K$ creates no new successes; it merely redistributes the same expected successes across fewer prompts to raise within-prompt contrast at the expense of independent prompt coverage. Group size, curriculum, and SFT therefore act on distinct terms of the learnability boundary and are not interchangeable fixes for sparse reward.

### How training stages reshape the boundary

| Stage or intervention | Primary effect on the next stage |
| --- | --- |
| Stronger pretraining | Raises conditional competence and puts useful actions into support |
| Reasoning-trace SFT | Raises trajectory support across intermediate decisions and teaches interaction format |
| Answer-only SFT | Sharpens the final-answer mode without building comparable trajectory diversity |
| Curriculum or task decomposition | Cuts effective decision depth $D$, moving cold tasks into the contrastive band |
| Larger rollout groups | Trades prompt coverage for higher within-group contrast at fixed rollout count |
| Off-policy distillation | Injects correct behaviors the student would rarely or never sample on its own |
| On-policy distillation | Transfers teacher structure on student-visited states with lower mismatch |
| Online RL | Converts reward contrast already present under the current policy |

Viewed through support and contrast, SFT-then-RL and RL-zero obey the same mechanics. SFT is one way across the cold boundary, not the only one: strong pretraining, large rollout budgets, curricula, or privileged rollout acquisition ([`pedagogy_sandbox/`](../pedagogy_sandbox/)) can cross it as well. Off-policy teaching becomes irreplaceable specifically when correct actions have near-zero probability under the student. The upper boundary matters just as much and gets far less attention: once prompts saturate into all-success groups, additional binary-reward updates carry no task information, and further gains require harder tasks or finer verification.

## Mid-training, scaling laws, and five testable claims

[*Understanding Reasoning from Pretraining to Post-Training*](https://arxiv.org/abs/2607.16097v1) fits empirical scaling laws along a from-scratch pretraining manifold where model size and pretraining tokens jointly parameterize downstream RL. Along that manifold, the paper documents four striking regularities without deriving them: log-linear RL reward curves, an RL slope growing with pretraining tokens, `pass@k` stagnation at large $k$, and a compute-optimal RL compute share rising from 5% to 28%. In its controlled chess pipeline, the paper also observes heterogeneous policy evolution under RL: sharpening already-preferred correct moves on easier states, surfacing buried correct moves on harder states, and occasionally amplifying wrong modes instead.

Practical mid-training breaks that single-manifold parameterization. When a generically pretrained model undergoes thin domain adaptation, total domain loss decouples from general decision competence. Two checkpoints matched on total domain loss can carry very different $q$ histograms and behave completely differently under RL. In particular, if one adapted branch concentrates more mass inside the contrastive band while another retains a deeper reservoir, their RL curves should **cross**: the band-heavy branch wins at small RL compute because more tasks convert immediately, whereas the reservoir-heavy branch pulls ahead once the band drains. Along the paper's from-scratch manifold, initial RL accuracy and log-compute slope co-move, forbidding any crossing at matched pretraining loss.

This frames the central question of the sandbox: **which checkpoint-local coordinate predicts RL's payoff regardless of training history, and what stopping rule for domain adaptation follows from it?** Underneath the aggregate scaling laws, the mechanistic question is whether pretraining and SFT aid RL by moving tasks into the contrastive band, and whether that mediator explains when RL sharpens, discovers, or amplifies wrong modes.

Two domains play complementary roles in testing this. **Chess** is our exact instrument: it ships released checkpoints, corpora, and RL curves organized into five difficulty bins `B1`–`B5` (easiest to hardest), and legal board moves provide the exact branching factor $b$ at every state. In [`coordinate_eval.py`](coordinate_eval.py), decision-entropy-weighted cross-entropy weights each uncertain decision's NLL by $\log_2(b)$, giving forced moves zero weight ($\log_2 1 = 0$) and wide tactical choices the largest weight without approximation. **Math** (OLMo-2 with NuminaMath, GSM8K, and MATH) is the realistic mid-training transfer target, where decision weighting requires a proxy such as answer-span restriction or verifier-step entropy.

One theoretical object plausibly generates all four empirical regularities from the paper: a task-level $q$ distribution evolving under the band-limited operator $M(q, K)$. Writing that evolution down yields five falsifiable claims:

1. **Log-linear RL curves are a window artifact.** For depth-heterogeneous tasks ($q = p^D$), $\log q = D \log p$ is spaced linearly in depth, so each decade of RL compute converts a roughly constant task mass. This gives log-linear reward whose slope equals the task density per decade near the band, and predicts sub-log-linear bending once the reservoir depletes past step 1000 (where the published curves stop).
2. **Total loss is the wrong coordinate off the from-scratch manifold.** Cross-entropy mixes calibration with decision competence, which mid-training decouples. Decision-entropy-weighted loss, mediated by contrast mass, should transfer across training histories without needing a separate mid-training scaling law.
3. **`pass@k` cannot durably improve for $k$ above the training group size $K$.** Group-centered credit only reaches moves sampled inside a group (roughly $\pi(a) \gtrsim 1/K$), while policy sharpening drains tail probability below that threshold. The paper's $K=8$ runs improving `pass@8` without moving `pass@16` are one slice; sweeping $K$ is the causal test.
4. **The compute-optimal RL share is a crossover condition.** Pretraining improves $q$ globally ($dq/dT$), whereas RL moves $q$ only inside the contrastive band ($dq/dC$). Equating their marginal returns derives the observed 5%–28% RL share and yields a mid-training stop rule: halt domain adaptation when decision-weighted loss plateaus, not when total loss does.
5. **Wrong-mode amplification is partly a credit artifact.** In the released chess worker, teacher-forced reply replay keeps generating moves after an error and assigns the failed trajectory's sequence advantage to post-error tokens conditioned on incompatible reference replies (60% of sampled actions at horizon 6). Strict termination or post-error masking should cut wrong-mode amplification on harder bins `B3`–`B5` at matched compute.

## Environments

### Analytical unique-path environment

[`env.py`](env.py) implements a tabular unique-path task with branching factor $A$ and exact initial correct-action probability $p_0$. Any wrong move terminates the episode with reward 0; completing the full path gives reward 1. [`train.py`](train.py) trains with Adam and group-centered policy gradient (mean-centered by default, or GRPO std-normalized via `--advantage_normalization std`), logging exact policy probabilities beside sampled group statistics: terminal success, `pass@K`, exact and sampled mixed-group rates, depth-wise state reach, and expected trajectory length.

```bash
python -m learnability_sandbox.train \
  --horizon 3 \
  --initial_correct_probability 0.5 \
  --group_size 8 \
  --groups_per_step 64 \
  --num_steps 200 \
  --num_seeds 3 \
  --output results/learnability_h3.csv
```

### Chess puzzle instrument

[`chess_env.py`](chess_env.py) delegates UCI parsing, legality checks, and board transitions to `python-chess`, implementing both the paper's stated immediate-termination protocol (`strict_termination`) and the reply-replay behavior present in the released worker (`teacher_forced_reply_replay`). [`paper_chess.py`](paper_chess.py) calibrates controlled policies on the public [`chess-rl-data-balanced@022e7bbe`](https://huggingface.co/datasets/chess-pre-to-post/chess-rl-data-balanced/tree/022e7bbe9ff36b58299ec44f8da08f8324ef5330) dataset. That balanced dataset serves as an environment-topology panel and should not be conflated with the easy-skewed training mix used in the paper's own RL runs. The frozen released codebase is [`pavelslab-nyu/pre2post-chess@256e8b64`](https://github.com/pavelslab-nyu/pre2post-chess/tree/256e8b64d1c4b331e6d327c281169ce4959235c4).

Each puzzle specifies a pre-trigger `FEN`, opponent trigger `Moves[0]`, solver actions `Moves[1::2]`, opponent replies `Moves[2::2]`, and solver sequence `reward_model.ground_truth`. Under `strict_termination`, any malformed, illegal, or wrong solver move ends the trajectory with reward 0. The controlled policy picks the target move with probability $p$ whenever at least two legal moves exist and always plays forced moves correctly, so the governing exponent is decision depth $D$ rather than raw solution horizon $H$.

```bash
python -m learnability_sandbox.paper_chess \
  --input_path /path/to/train_v4_dataset_balanced_multi_turn.parquet \
  --correct_probability 0.6 \
  --group_size 8 \
  --num_seeds 3 \
  --protocol both \
  --output_path results/paper_chess_protocol_ablation_p06_k8.csv
```

## Empirical results

The seven results below move step by step from calibrating the analytical boundary on real puzzle topology, through the drift law and latent-reasoning instrument tests, to observational tests on the paper's released RL and SFT sweeps.

### Result 1: Puzzle topology preserves the analytical boundary

Every one of the 53,225 public puzzles satisfies the alternating move-line and terminal-reward contract, spanning 133,737 solver states across horizons 1 through 6. Only 469 states have a single forced legal move. Comparing exact predictions against three-seed empirical means at $p = 0.6$ and $K = 8$:

| Horizon | Puzzles | Mean $D$ | Exact reward | Sampled reward | Exact mixed | Sampled mixed |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5,495 | 1.000 | 0.6000 | 0.5996 | 0.9825 | 0.9821 |
| 2 | 23,226 | 2.000 | 0.3600 | 0.3609 | 0.9716 | 0.9724 |
| 3 | 18,314 | 2.986 | 0.2181 | 0.2180 | 0.8589 | 0.8587 |
| 4 | 4,484 | 3.972 | 0.1321 | 0.1324 | 0.6757 | 0.6762 |
| 5 | 1,324 | 4.952 | 0.0805 | 0.0802 | 0.4860 | 0.4829 |
| 6 | 382 | 5.953 | 0.0482 | 0.0501 | 0.3253 | 0.3360 |

Forced moves are rare enough that mean $D$ tracks horizon $H$ tightly, and the analytical law holds directly on real chess puzzles. At horizon 6, a policy that is 60% accurate on every decision completes only about 5% of trajectories and leaves roughly two-thirds of its $K=8$ groups without any task direction. This is the first bridge to the pretraining-to-RL scaling law: small improvements in per-decision competence compound multiplicatively across depth, shifting the fraction of contrastive groups nonlinearly rather than proportionally.

### Result 2: Reward availability and causal credit are distinct

Although the paper describes immediate termination after a wrong move, the released [`fsdp_workers.py`](https://github.com/pavelslab-nyu/pre2post-chess/blob/256e8b64d1c4b331e6d327c281169ce4959235c4/rl/verl/workers/fsdp_workers.py) pops the next recorded opponent reply whenever the model emits `<call_env>`, and [`reward_function_multiturn.py`](https://github.com/pavelslab-nyu/pre2post-chess/blob/256e8b64d1c4b331e6d327c281169ce4959235c4/rl/verl/reward_function_multiturn.py) checks the complete solver sequence only afterward (`teacher_forced_reply_replay`).

For any fixed action plan with per-step correctness probabilities $p_t$, both protocols award 1 iff every move is correct ($q = \prod_t p_t$), leaving terminal rewards and mixed-group rates identical. Their trajectory distributions diverge cleanly: strict termination stops at the first error with expected length

```math
L_{\text{strict}} = \sum_{t=1}^{H} \prod_{j < t} p_j
```

whereas reply replay always collects all $H$ solver moves, appending $H - L_{\text{strict}}$ post-error actions after success has already become impossible. Supplying the exact same sampled $K \times H$ action plans to both environments eliminates policy-sampling variance and isolates the transition protocol alone:

![Stacked bars showing strict trajectory length and additional post-error actions under teacher-forced reply replay across puzzle horizons one through six.](figures/teacher_forced_reply_ablation.png)

*Reply replay preserves the full horizon by adding actions after strict termination would have ended the trajectory. Percentages show the share of replay actions generated after the first error.*

| Horizon | Strict actions | Replay actions | Replay post-error actions |
| ---: | ---: | ---: | ---: |
| 1 | 1.0000 | 1.0000 | 0.0000 |
| 2 | 1.6000 | 2.0000 | 0.4000 |
| 3 | 1.9628 | 3.0000 | 1.0372 |
| 4 | 2.1813 | 4.0000 | 1.8187 |
| 5 | 2.3158 | 5.0000 | 2.6842 |
| 6 | 2.3925 | 6.0000 | 3.6075 |
| All puzzles | 1.7354 | 2.5127 | 0.7773 |

Terminal rewards and mixed-group rates agree identically in every paired seed-by-horizon aggregate. Across all puzzles, replay adds 44.8% more solver actions, with 30.9% of replay actions generated after the first error and 60.1% at horizon 6. Because the released worker masks injected opponent replies while keeping subsequent model tokens active in the loss, failed trajectories assign sequence-level negative advantages to moves chosen after failure was already sealed, conditioned on a context that combines a model mistake with a reply from the incompatible reference line. Reward availability is preserved identically while the causal meaning of the update is altered.

### Result 3: The $q^2$ drift law behind the reservoir

The reservoir picture rests on one local law: under group-centered credit, the expected drift of a task's success probability scales as $q^2$ at small $q$. For one plain-SGD step on our tabular softmax policy with $A$ actions and uniform wrong-action probabilities $(1 - p)/(A - 1)$ at each of $D$ decisions:

```math
\mathbb{E}[\Delta q] \propto \lVert \nabla_\theta q \rVert^2 = q^2 \lVert \nabla_\theta \log q \rVert^2 = \frac{A}{A - 1}\, q^2\, D (1 - p)^2
```

At fixed branching factor $A$ ($A = 4$ here), the drift scales as $q^2 D (1 - p)^2$. Under mean-centered advantages, differentiating $q$ pulls out one factor of $q$, and squaring the gradient squares it. Under std-normalized advantages, rescaling lifts mixed-group advantages from $O(q)$ to $O(1)$ while mixed groups arrive only at rate $Kq$, restoring the second factor of $q$. Both estimators therefore share the $q^2$ exponent and differ in speed by roughly $\sqrt{K}$ in the cold limit (specifically $\sqrt{K / (1 - 1/K)}$ when mixed groups contain a single success).

[`analytical_drift.py`](analytical_drift.py) tests these predictions directly with plain per-prompt SGD (rather than Adam as in `train.py`) so the measured slope reflects the estimator's own expectation free of adaptive step-size rescaling. Normalizing out the $D(1 - p_0)^2$ prefactor before regressing on $q_0$:

| Measurement | Prediction | Measured |
| --- | --- | --- |
| $\log(\dot{q} / (D(1-p_0)^2))$ vs $\log q_0$ slope, mean baseline | 2 | 1.94 / 1.96 / 1.95 (K=4/8/16) |
| Same, std normalization | ~2 | 1.87 / 1.87 / 1.79 |
| std / mean drift ratio at fixed task | grows as $\sqrt{K}$ | 2.4 / 2.7 / 3.2 (K=4/8/16) |
| Conversion-time ratio per halving of $q_0$ (cold end) | 2 | 1.91–1.92 (mean), 1.85–1.89 (std) |

Integrating $dq/dt = c\,q^2$ yields a conversion time proportional to $1/q_0$, so halving $q_0$ doubles the steps needed to cross success 0.5. Across an equal-weight mixture of depths 1 through 8, those geometrically spaced conversion times sweep out the log-linear reward curve of Claim 1 until the deepest tasks exhaust. Warm starts convert faster than the cold asymptote (pooled power-law exponent 0.8 instead of 1.0) because of the $D(1-p)^2$ prefactor and proximity to the band. Practically, this shows that advantage normalization shifts the rate constant without altering the band geometry or log-linear form; the observable signature separating estimators is the $K$-dependence of the slope.

![Three panels: early drift against initial success probability with slope-2 reference, conversion time against inverse initial success probability for both advantage estimators, and the depth-mixture success curve against log training step showing the log-linear window.](figures/analytical_drift.png)

```bash
python -m learnability_sandbox.analytical_drift
```

### Result 4: Latent reasoning breaks teacher-forced $\hat{q}$ on the RL grammar

Because opponent replies are injected rather than generated, the teacher-forced line probability $\hat{q}_{\text{TF}} = \exp(-\texttt{line\_nll})$ from [`coordinate_eval.py`](coordinate_eval.py) equals exact task success $q$ whenever a model emits moves directly. On 81-token pretrained checkpoints, `coordinate_eval.py` strips `<T>` from the prompt so the model scores the move sequence immediately, making $\hat{q}_{\text{TF}}$ exact by construction. On 85-token SFT and RL checkpoints, however, the prompt ends in `<T>` and rollouts generate a latent think block (around 700 tokens at horizon 1) before closing `</T>` and outputting a move. Scoring solver moves immediately after `<T>` therefore suppresses thinking altogether and measures only the direct-move ("reflex") probability, whereas sampled rollouts marginalize over reasoning paths.

Joining teacher-forced $\hat{q}$ against $n=16$ rollouts of the released step-1000 RL checkpoint on 1,160 reconstructed `B1`–`B4` puzzles ([`qhat_validation.py`](qhat_validation.py)):

| Subset | Teacher-forced $\hat{q}$ | Rollout success | Spearman | Above 99.9% binomial envelope |
| --- | ---: | ---: | ---: | ---: |
| All (`B1`–`B4`) | 0.020 | 0.208 | 0.57 | 35.9% |
| `B1` | 0.040 | 0.425 | 0.56 | 64.3% |
| `B4` | 0.008 | 0.035 | 0.28 | 10.1% |

Zero puzzles fall significantly below the binomial envelope: thinking acts strictly in one direction, lifting mean success ten-fold (0.020 to 0.208) even in a 20M-parameter model. Extreme puzzles with reflex $\hat{q} \approx 10^{-7}$ achieve 60% sampled success, and rank correlation drops to 0.28 on `B4`.

![Scatter of empirical rollout success against teacher-forced success probability with the binomial envelope, and the decile calibration curve an order of magnitude above the diagonal.](figures/qhat_validation_rl20m_a0400_step1000.png)

This caveat strengthens the experimental design rather than undermining it. Chess pretraining stays the exact direct-move regime where teacher forcing equals $q$, while chess SFT and RL share the exact latent-reasoning structure of math. We can therefore test cheap surrogate coordinates against sampled $\hat{q}$ inside chess before committing to the math transfer.

### Result 5: Teacher-forced coordinates invert across the format boundary

Inspecting the released `20m_C_6p5e18_alpha0.400/final` checkpoint shows it carries the 81-token pretraining vocabulary: it is the pretrained base, and no standalone SFT checkpoints were released (the earliest post-SFT artifacts are RL step 50 in verl runs and step 20 in miles runs). Anchoring shells (`saturated` $\ge 0.9$, `band` $[0.05, 0.9)$, `cold` $[10^{-3}, 0.05)$, `deep_cold` $< 10^{-3}$) to the exact pretrained base $\hat{q}$ across the full `B1`–`B5` panel ([`transfer_shells.py`](transfer_shells.py)):

| Coordinate | Pretrain base | RL 50 | RL 1000 | RL 5000 |
| --- | ---: | ---: | ---: | ---: |
| Total CE | 0.476 | 1.045 | 1.028 | 1.115 |
| Decision CE | 1.76 | 3.22 | 3.25 | 3.94 |
| Mean teacher-forced $\hat{q}$ | 0.099 | 0.010 | 0.016 | 0.012 |
| Contrast mass ($K=8$) | 0.306 | 0.066 | 0.091 | 0.070 |

Two distinct regimes appear across this series. Crossing the format boundary from pretrain base to RL step 50 (which spans SFT plus 50 RL steps) collapses teacher-forced $\hat{q}$ by an order of magnitude in every shell, not because competence fell, but because the policy now prefers entering a think block after `<T>` instead of emitting a direct move. Inside RL, teacher-forced coordinates then move non-monotonically: $\hat{q}_{\text{TF}}$ ticks up slightly at step 1000 while published `pass@1` climbs, after which late RL drains the direct reference line and drives decision CE from 3.25 to 3.94 by step 5000. Median teacher-forced $\hat{q}$ finishes 1.5 to 1.9 decades below the base in every shell, including the 528-puzzle band shell whose exact base contrast mass was 0.72.

![Shell medians of teacher-forced q_hat across the base-to-RL series, all falling across the format boundary, beside the per-checkpoint reservoir histograms shifting left with a growing deep tail.](figures/transfer_shells_rl20m_a0400.png)

Because these numbers track the direct-move distribution rather than sampled success, they do not yet test the diagonal approximation (whether RL lifts tasks it never solved inside a group); that requires sampled $\hat{q}$ across multiple RL steps. As an audit of the coordinate instrument, however, the conclusion is sharp: regressing across pretraining and thinking checkpoints with teacher-forced loss mixes quantities moving in opposite directions. Off the pretraining format, coordinates must be computed on sampled rollouts or separated by a gate-and-aim decomposition that splits first-token think-vs-move probability from move identity. Recovering exact SFT step 0 requires training an SFT checkpoint locally from the released `sft_v1_200m_90k` corpus.

### Result 6: `pass@k` stagnation above $K$ and tail depletion in released RL curves

Because $\mathrm{pass@}k = 1 - \mathbb{E}[(1 - q)^k]$ is a moment transform of the task-level $q$ histogram, the published `pass@k` curves ($k \in \{1, 4, 8, 16\}$) in `rl_curve_points.csv` already provide a model-free window onto reservoir dynamics. [`released_curve_analysis.py`](released_curve_analysis.py) examines all 14 released RL runs spanning 20m to 680m parameters and $\alpha \in [0.05, 1.0]$, every one trained at $K=8$.

The gain profile confirms Claim 3 observationally across the full run grid. From first to last evaluation step, `pass@1` improves by +0.02 to +0.09, yet the median ratio of `pass@16` gain to `pass@1` gain is -0.05. Under conservative unpaired binomial SEs on the fixed panel, 13 of 14 runs show no significant gain at $k=16$. The sole run clearing two SEs is precisely the exception the theory predicts: the weakest-pretrained 200m checkpoint ($\alpha = 0.05$, gain +0.026), whose success distribution lies low enough that the $K=8$ contrastive band still overlaps the region where `pass@16` has sensitivity.

Tail-difference depletion tightens the picture further. The model-free difference $\mathrm{pass@}16 - \mathrm{pass@}8$ isolates mass roughly half a decade below the $K=8$ band, and it declines in all 14 of 14 runs across every model scale. Diagonal conversion drains this slice from its upper edge while only broad off-diagonal generalization could refill it from below; net depletion everywhere bounds off-diagonal transfer strictly below diagonal drain through step 1000. Inverting the four `pass@k` moments via constrained non-negative least squares onto five fixed atoms (`frozen` 0.0, `deep_cold` 0.002, `cold` 0.05, `band` 0.3, `saturated` 0.95) visualizes the same reservoir sweep on 20m ($\alpha = 0.4$): saturated mass climbs, the cold shell drains, deep-cold mass remains frozen, and the contrastive band holds a quasi-steady level as cold inflow balances conversion.

![Three panels: pass@k gain against k for every released run collapsing to zero at k=16, the pass@16 minus pass@8 tail mass declining across training in all runs, and deconvolved shell masses for the 20m alpha = 0.4 run showing saturated mass rising while cold mass drains.](figures/released_curve_claim3.png)

Two boundaries limit what published aggregates can settle: the released curves stop at step 1000 before Claim 1's late reservoir depletion bends the curve, and four moments can only resolve coarse shells, leaving the model-free gain and tail-difference profiles as the primary evidence.

```bash
python -m learnability_sandbox.released_curve_analysis
```

### Result 7: SFT dose-response and the thinking format effect

The released `all_sft_models.csv` grid gives an existing off-manifold axis close to our mid-training question: 8 pretrained bases carry SFT models at two SFT compute fractions each, and 19 bases carry matched `thinking` and `nonthinking` SFT variants at identical dose. [`sft_dose_analysis.py`](sft_dose_analysis.py) applies the Result 6 deconvolution and model-free tail moments across this sweep.

Along the SFT dose axis, two effects pull in opposite directions. Deconvolved $K=8$ contrast mass rises with SFT dose in all 8 of 8 bases (median gain +0.18), showing that adaptation continues lifting cold tasks into the contrastive band across the released dose range. Yet the model-free sub-band tail $\mathrm{pass@}16 - \mathrm{pass@}8$ exhibits the predicted non-monotone turnover: it grows with dose in all four 50m bases (weaker models at smaller doses) and *shrinks* in 3 of 4 200m bases (stronger models at larger doses), with the loss deepening monotonically in pretraining allocation from -0.008 at $\alpha = 0.2$ to -0.021 at $\alpha = 1.0$. Domain adaptation fills the near-band reservoir first and then begins draining it, producing exactly the inversion a mid-training stopping rule must catch.

Comparing `thinking` against `nonthinking` at matched base and dose isolates an equally clean format effect. On `pass@1`, the gap straddles zero (median +0.007, negative on every weakest-$\alpha$ base), whereas on the sub-band tail $\mathrm{pass@}16 - \mathrm{pass@}8$ it is positive in 18 of 19 pairs (median +0.034; the single negative pair is the weakest 200m base). At the SFT stage, then, the thinking format buys little immediate accuracy; its primary contribution is thickening the sub-band tail that $K=8$ RL consumes next. The largest `pass@1` gain (+0.07 to +0.09) occurs on the thin-SFT, high-compute 200m pair, the corner closest to realistic mid-training.

![Three panels: deconvolved contrast mass rising with SFT dose in every base, the model-free sub-band tail rising for 50m bases and falling for 200m bases, and the thinking-versus-nonthinking scatter with nearly all pairs above zero on the tail axis while straddling zero on pass@1.](figures/sft_dose_response.png)

Three limits qualify how far this grid reads: two doses per base give direction without curvature, dose ranges vary across model sizes (coupling dose with base strength rather than isolating a within-base reversal), and four-moment deconvolution stays coarse. Because `nonthinking` SFT checkpoints emit moves directly without `<T>` reasoning blocks, they also provide an ideal rollout-free target for certifying the teacher-forced coordinate chain end to end against published `pass@k`.

```bash
python -m learnability_sandbox.sft_dose_analysis
```

## Status of claims and open experiments

| Claim | Established by Results 1–7 | Open test |
| --- | --- | --- |
| 1. Log-linear window | Drift slope 2, $\sqrt{K}$ scaling, $1/q_0$ conversion doubling, and log-linear mixture verified analytically (Result 3); steady-state sweep visible in released curves (Result 6). | Evaluate local step-5000 checkpoints for predicted sub-log-linear bending past step 1000. |
| 2. Decision-weighted coordinate | Teacher-forced $\hat{q}$ is exact on direct-move formats but breaks across the think boundary (Results 4–5); on-manifold 50m ($n=5$) coordinates are collinear ($r \approx -0.91$). | Calibrate near-SFT checkpoints, pre-register branch ratios, run the chess decoupling fork, and test math proxies. |
| 3. `pass@k` stagnation above $K$ | Confirmed observationally at $K=8$ (13/14 runs flat at `pass@16`, tail drains in 14/14, Result 6). | Causal GRPO sweep over $K \in \{4, 8, 32\}$ at matched compute. |
| 4. Allocation crossover & stop rule | Released SFT sweep shows non-monotone tail turnover with dose and tail-thickening from thinking format (Result 7). | Within-base mid-training dose curve and crossing check on the decoupling fork. |
| 5. Replay credit artifact | Replay adds 44.8% solver actions and 60.1% post-error tokens at horizon 6 while leaving terminal reward unchanged (Result 2). | RL training ablation: strict termination vs reply replay vs post-error masking on `B3`–`B5`. |

Ordered sequence of open experiments, structured so theory and instrument calibration gate the heavier training runs:

1. **Instrument certification (`B5` completion).** Finish $n=16$ multi-turn rollouts on `B5` for the released step-1000 RL checkpoint (alongside completed `B1`–`B4` in Result 4), verifying canonical board scores and released-scorer parity against published numbers.
2. **Full 25-checkpoint coordinate regression.** Re-run [`coordinate_eval.py`](coordinate_eval.py) across all released checkpoints with per-puzzle `line_nll`, keeping pretraining and thinking formats strictly separate (per Result 5). Interim 50m runs ($n=5$) already show all loss coordinates correlating near -0.91 with RL slope, confirming on-manifold collinearity and motivating the decoupling fork.
3. **Near-SFT $\hat{q}$ calibration and nonthinking certification.** Extend the Result 4 calibration join to RL step 50 and to a locally trained SFT step-0 checkpoint (from `sft_v1_200m_90k`) to determine whether teacher-forced histograms or a gate-and-aim surrogate can replace expensive `pass@n` rollouts when pre-registering the fork. Independently certify the direct-move coordinate chain by predicting published `pass@k` on the released `nonthinking` SFT checkpoints with zero rollouts.
4. **Pre-registered fork predictions.** Derive dimensionless branch ratios (decision-CE gap at matched total CE and implied GRPO slope ratios via contrast mass) so architecture and step-size constants cancel before launching training.
5. **Chess decoupling fork.** Continue pretraining two branches (generic vs domain-skewed) to matched total domain loss, measure decision-weighted loss, contrast mass, and `pass@k`, and test the crossing prediction under small-scale GRPO.
6. **Math transfer.** Prepare OLMo-2 base checkpoints, GSM8K/MATH evaluation panels, and candidate decision-weighting proxies (answer-span restriction, verifier-step entropy, sampled `pass@n` histograms); test whether the proxy that tracks sampled $\hat{q}$ in chess transfers to math.
7. **Late reservoir curvature and sampled diagonal test.** Evaluate local step-5000 checkpoints for sub-log-linear curvature past step 1000, and track sampled $\hat{q}$ (using per-decision Monte Carlo for tail resolution) across a denser RL series for a direct task-level test of off-diagonal transfer.
8. **Group-size sweep.** Run GRPO at $K \in \{4, 8, 32\}$ at matched compute to test whether `pass@k` gains track $K$ (Claim 3) and whether slope scaling matches Result 3's estimator constants.
9. **Credit-protocol intervention.** Train RL under strict termination, teacher-forced reply replay, and post-error masking at matched compute to test Claim 5's prediction on `B3`–`B5` wrong-mode amplification.

## Token-level released-pipeline substrate

To keep checkpoints, prompts, rollouts, and rewards exchangeable with the released chess artifacts, the sandbox implements the full token-level pipeline alongside the abstract environments.

Two rewards coexist deliberately. Canonical evaluation replays each rollout's structurally recorded submitted moves through the strict `python-chess` board (`board_verdict`). A separate parity scorer preserves the released text-parsing scorer verbatim, including known defects such as castling always converted as White, so any discrepancy against published numbers is measured directly rather than assumed away.

Parity checks are enumerative. The vendored LAN tokenizer matches the frozen released source with zero mismatches across all 53,225 training prompts, 80,512 recorded environment replies, and 2,000 eval sequences. Both vocabulary layouts (81-token pretrain and 85-token SFT/RL) match shipped `vocab.json` files, the parity scorer reproduces recorded eval-log scores, and a golden-fixture state-machine suite runs locally against pinned artifacts. The withheld 1,480-puzzle `B1`–`B5` test set (matching the paper's bin counts) is reconstructed from released eval logs, where teacher forcing prints true replies after `<call_env>`, and cross-validated against the open Lichess puzzle database. Pinned artifact revisions live in the data directory's manifest.

## Code map

- [`env.py`](env.py): analytical unique-path environment, exact metrics, and group-centered updates (`mean` or GRPO `std`).
- [`train.py`](train.py): multi-seed CLI for the analytical environment.
- [`analytical_drift.py`](analytical_drift.py): $q^2$ drift scaling, estimator rate ratios, conversion times, and depth-mixture log-linear sweep (Result 3).
- [`qhat_validation.py`](qhat_validation.py): calibration of teacher-forced $\hat{q}$ against sampled rollout success (Result 4).
- [`transfer_shells.py`](transfer_shells.py): shell decomposition of teacher-forced $\hat{q}$ across a checkpoint series (Result 5).
- [`released_curve_analysis.py`](released_curve_analysis.py): `pass@k` gain profiles, tail-difference depletion, and shell deconvolution on released RL curves (Result 6).
- [`sft_dose_analysis.py`](sft_dose_analysis.py): SFT dose-response and thinking-vs-nonthinking format analysis (Result 7).
- [`chess_env.py`](chess_env.py): strict and teacher-forced chess puzzle environments and protocol registry.
- [`paper_chess.py`](paper_chess.py): paired controlled-policy calibration on the released puzzle dataset (Results 1–2).
- [`lan_tokenizer.py`](lan_tokenizer.py): vendored LAN tokenizer, both vocabulary layouts, move rendering, and move grammar.
- [`multi_turn.py`](multi_turn.py): token-level multi-turn rollout state machine, reply protocols, canonical board scorer, and released parity scorer.
- [`puzzle_data.py`](puzzle_data.py): token-level puzzle data contract (prompt + validated move line) and parquet loader.
- [`eval_puzzles.py`](eval_puzzles.py): reconstruction of the withheld `B1`–`B5` test panel from released eval logs and Lichess.
- [`evaluate_checkpoint.py`](evaluate_checkpoint.py): multi-turn `pass@k` evaluation of released checkpoints under either reply protocol.
- [`coordinate_eval.py`](coordinate_eval.py): per-puzzle total, decision, and entropy-weighted CE plus `line_nll`.
- [`figures/`](figures/): figures for Results 2–7.

Raw experiment outputs and large checkpoints stay outside git. This README carries the derivations, protocols, measured results, and open tests needed to follow the work standalone.
