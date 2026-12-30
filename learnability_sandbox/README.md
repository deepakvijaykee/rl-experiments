# When Does Binary RL Have a Learning Signal?

Before any RL algorithm can decide how to weight updates ([`rl_sandbox/`](../rl_sandbox/)), the policy, the task, and the rollout budget must produce both correct and incorrect completions on the same prompt. Under group-based RLVR methods like GRPO or RLOO, all-fail groups give zero advantage, and all-pass groups give zero advantage too.

Two checkpoints can therefore share the exact same `pass@1`, or the exact same domain cross-entropy, yet behave completely differently once RL starts. What matters is how many prompts sit in the middle range where sampled groups mix passes and fails, versus how many remain too hard for RL to touch.

This package studies that prompt-level pass-rate distribution from two angles. First, an exact tabular multi-step task derives and tests how fast binary RL moves a prompt. Second, an empirical study of the released chess checkpoints, puzzles, and `pass@k` curves from [*Understanding Reasoning from Pretraining to Post-Training*](https://arxiv.org/abs/2607.16097v1) checks those predictions on real multi-turn runs.

Auditing the released chess artifacts uncovered two concrete surprises before we trained any new models. The chess RL worker contains a reply-replay bug that corrupts token-level credit assignment after a mistake, and chain-of-thought formatting creates a ten-fold accuracy lift that breaks teacher-forced loss comparisons. Switching to a model-free `pass@k` analysis then let us track how RL and SFT move prompts across difficulty levels in all 14 released RL runs and the SFT sweep.

## 1. Mixed-reward groups and how fast binary RL improves pass rate

Consider a multi-step task with one correct action sequence spanning $D$ uncertain decisions. If policy $\pi_\theta$ picks the right move with probability $p_t$ at step $t$ along that path, its probability of solving prompt $x$ is

```math
q = \prod_{t=1}^{D} p_t
```

When per-step accuracy is uniform ($p_t = p$), this simplifies to $q = p^D$.

Now draw a group of $K$ completions for prompt $x$. (We write $K$ for group size throughout this package to match the figure labels.) All-fail and all-pass groups give zero centered advantage. A prompt produces a nonzero gradient only when its group contains at least one pass and one fail, which happens with probability

```math
M(q, K) = 1 - q^K - (1 - q)^K
```

This curve splits any prompt set into three regimes. Prompts with $qK \ll 1$ are **too hard**, so almost every group is all-fail and online RL gets no signal. Prompts in the middle are **mixed**, so passes and fails appear together and RL can reinforce right moves. Prompts with $(1 - q)K \ll 1$ are **already solved**, so almost every group is all-pass and binary rewards stop helping.

At $K = 8$, prompts with $M(q, 8) \ge 0.5$ span roughly $q \in [0.083, 0.917]$, about one order of magnitude in $q$. Unsolved prompts below that range can convert under RL only if they rise high enough to produce mixed groups.

Splitting a fixed rollout budget of $B$ completions into $B / K$ groups of size $K$ yields $Bq$ expected passes and $(B / K) M(q, K)$ expected mixed groups. Increasing $K$ does not create more successes. It concentrates the same expected successes into fewer prompts to raise the chance of mixed groups, at the cost of seeing fewer distinct prompts.

Common post-training levers act on different parts of this boundary. Stronger pretraining raises per-step accuracy $p_t$. Chain-of-thought SFT teaches the output format and raises probability on valid reasoning paths, whereas answer-only SFT mostly sharpens final answers. Curricula shorten effective depth $D$, while distillation ([`opd_sandbox/`](../opd_sandbox/)) and answer-conditioned teachers ([`pedagogy_sandbox/`](../pedagogy_sandbox/)) supply right completions when $\pi_\theta$ almost never samples one. Both SFT-then-RL and RL-zero follow these same rules, and the solved ceiling matters as much as the hard floor: once prompts pass on every rollout, binary RL has nothing left to learn until prompts get harder or rewards become finer.

To predict how the pass-rate histogram moves during RL, we start with a per-prompt baseline. Assume each prompt improves only from its own rollouts, with no cross-prompt generalization from easier prompts. Measuring how well that baseline holds against cross-prompt transfer is one of the main empirical checks below.

### Checking the $q^2$ learning rate (`analytical_drift.py`)

Under per-prompt SGD, expected progress at small $q$ follows a local square law: pass rate grows as $q^2$. An unbiased policy gradient moves parameters in expectation along $\nabla_\theta q$, so the first-order gain in pass rate is proportional to $\lVert \nabla_\theta q \rVert^2$. On our tabular softmax policy (`env.py`) with $A$ actions ($A = 4$ here) and equal probability $(1 - p)/(A - 1)$ on each wrong action at every step,

```math
\mathbb{E}[\Delta q] \approx \nabla_\theta q \cdot \mathbb{E}[\Delta\theta] \propto \lVert \nabla_\theta q \rVert^2 = q^2 \lVert \nabla_\theta \log q \rVert^2 = \frac{A}{A - 1}\, q^2\, D (1 - p)^2
```

Both mean-centered and GRPO std-normalized advantages obey this $q^2$ law at small $q$. Single-pass mixed groups appear at rate $Kq$. Inside a single-pass group, mean-centered advantages are $1 - 1/K$ on the winning rollout and $-1/K$ on each failing rollout, giving exact expected gradient $(1 - 1/K)\nabla_\theta q$. Converting parameter motion into pass-rate gain multiplies by $\nabla_\theta q = q \nabla_\theta \log q$ a second time, producing the $q^2$ rate.

GRPO's std normalization divides every single-pass group by its population standard deviation (`unbiased=False`), which depends only on $K$ and not on $q$:

```math
\sigma = \sqrt{\frac{1}{K}\left(1 - \frac{1}{K}\right)}, \qquad \frac{\mathbb{E}[g_{\text{std}}]}{\mathbb{E}[g_{\text{mean}}]} \xrightarrow{q \to 0} \frac{1}{\sigma} = \sqrt{\frac{K}{1 - 1/K}}
```

Dividing by $\sigma$ therefore multiplies the cold-limit learning speed by $\sqrt{K / (1 - 1/K)}$ without changing the $q^2$ exponent.

Integrating the local drift rate $\dot{q} = dq/dt = c q^2$ from $q_0$ to $0.5$ gives a conversion time proportional to $1/q_0 - 2$, which approaches $1/q_0$ for hard prompts. Halving initial pass rate roughly doubles the training steps needed. Feed RL a mixture of task depths where $\log q_0 = D \log p_0$ is spaced evenly across depths, and each factor-of-10 increase in steps solves a roughly constant share of tasks. That produces a log-linear reward curve until the deepest tasks finish.

[`analytical_drift.py`](analytical_drift.py) tests all three predictions using plain per-prompt SGD, avoiding Adam's adaptive step scaling. Early drift slopes are averaged over 3 seeds across $p_0 = 0.15, 0.3, 0.5$ and depths $D = 2, 3, 4$ after dividing out $D(1 - p_0)^2$. Time-to-50% runs at $K = 8$ and $p_0 = 0.5$ (`seed=0`) over depths $D = 2$ through 8, since $D = 1$ already starts at 0.5. The `std / mean` and per-halving ratios below are read directly from the script's saved `drift.csv` and `conversion.csv`:

| Measurement | Prediction | Measured |
| --- | --- | --- |
| $\log(\dot{q} / (D(1-p_0)^2))$ vs $\log q_0$ slope, mean baseline | 2 | 1.94 / 1.96 / 1.95 ($K = 4 / 8 / 16$) |
| Same, GRPO std normalization | ~2 | 1.87 / 1.87 / 1.79 |
| `std / mean` drift ratio at fixed task | grows with $\sqrt{K}$ | 2.4 / 2.7 / 3.2 ($K = 4 / 8 / 16$) |
| Steps-to-50% ratio per halving of $q_0$ (hard end) | 2 | 1.91–1.92 (mean), 1.85–1.89 (std) |

The `std / mean` ratio grows slightly slower than the single-pass limit $\sqrt{K / (1 - 1/K)}$ (2.31, 3.02, and 4.13 for $K = 4, 8, 16$) because the grid includes easier tasks up to $q_0 = 0.25$, where $Kq_0$ reaches 4 and multi-pass groups reduce the ratio. That same multi-pass attenuation also flattens the fitted `std` slope from 1.87 down to 1.79 at $K = 16$. Shallow depths likewise convert faster than $1/q_0$ because of the $D(1 - p)^2$ factor and the $-2$ offset near 0.5, giving a pooled power-law exponent of 0.8 instead of 1.0. Switching from mean to std normalization shifts only the speed constant without changing the log-linear shape.

![Three panels: early drift against initial pass rate with slope-2 reference, steps to 50% pass rate against inverse initial pass rate for both advantage estimators, and the depth-mixture pass rate against log training step showing the log-linear window.](figures/analytical_drift.png)

> **Figure note:** Marker sizes in the left panel correspond to $K = 4, 8, 16$ from smallest to largest, using the same blue and orange estimator colors as the middle panel. Panel 3's title `"Reservoir sweep"` refers to the equal-weight depth mixture over depths 1 through 8.

## 2. Scaling laws, mid-training, and five testable claims

[*Understanding Reasoning from Pretraining to Post-Training*](https://arxiv.org/abs/2607.16097v1) measures RL scaling laws after from-scratch pretraining on multi-turn chess puzzles. Because the empirical sections below work directly on that paper's released models and logs, here is its setup in plain terms:

- **Puzzles and difficulty bins:** Each prompt is a multi-turn Lichess puzzle requiring $H = 1$ through 6 alternating solver moves and opponent replies. Evaluation groups puzzles into five difficulty bins `B1`–`B5` from easiest to hardest. Our reconstructed test set covers 1,480 puzzles across all five bins and 1,160 across `B1`–`B4`.
- **Models and compute budgets:** Released checkpoints span 20m to 680m parameters trained under pretraining compute shares $\alpha \in [0.05, 1.0]$ and SFT compute shares $\beta$. Both are fractions of total compute $C$, following the chess paper's notation (here $\beta$ is SFT share, distinct from the KL coefficient in `rl_sandbox` and `rlm_grpo`). All released RL runs use GRPO with group size $K = 8$ in either `verl` or `miles`.
- **Tokenization and format change:** Moves use Long Algebraic Notation (`LAN`). Pretrained base models use an **81-token** vocabulary and emit moves right after the puzzle prompt. SFT and RL models use an **85-token** vocabulary whose prompts end in `<T>`. They generate a chain-of-thought block of around 700 tokens even on 1-move puzzles, close `</T>`, emit a move, and emit `<call_env>` to receive the opponent's reply.

Across from-scratch pretraining runs, the paper reports four empirical regularities without deriving them: log-linear RL reward curves, steeper RL slopes after more pretraining tokens, `pass@k` flattening out at large $k$, and a compute-optimal RL share rising from 5% to 28%. It also observes mixed policy changes under RL, sharpening right moves on easy states, uncovering buried right moves on hard states, and sometimes reinforcing wrong moves.

Practical mid-training, via continued pretraining or SFT on a target domain, breaks the clean link between total loss and RL performance seen in from-scratch runs. Total cross-entropy averages over prompt context, formatting tokens, and forced moves. Two checkpoints with identical total domain loss can therefore put very different shares of prompts in the mixed-reward range versus too hard to solve. Under RL, their learning curves should **cross**: the checkpoint with more prompts already in the mixed-reward range wins early, while the one with stronger competence on harder prompts pulls ahead later.

This frames the main question of the sandbox: **which metric computed from a single checkpoint predicts RL's payoff across different training histories, and when should you stop mid-training?** Chess gives an exact testbed because legal board moves give the exact branching factor $b$ at every position. In [`coordinate_eval.py`](coordinate_eval.py), `entropy_weighted_ce` takes the $\log_2(b)$-weighted average of move negative log-likelihoods, giving forced moves zero weight ($\log_2 1 = 0$) and wide tactical choices the largest weight. Math (OLMo-2 on NuminaMath, GSM8K, and MATH) is our planned Phase 3 transfer target. No math code lives in this repo yet, and on math move weighting must be approximated by answer-span loss or verifier-step entropy.

Treating binary RL as a pass-rate histogram evolving under $M(q, K)$ and the $q^2$ law yields five falsifiable claims:

1. **Log-linear RL curves come from sweeping across task depths.** Because $\log q = D \log p$ spreads tasks roughly uniformly in $\log q_0$ and conversion time scales as $1/q_0$, each decade of compute solves a roughly constant share of tasks. This predicts that RL curves bend below log-linear once harder puzzles run out past step 1000, where published curves stop.
2. **Total cross-entropy fails after mid-training.** Total loss mixes formatting and forced moves with real decisions. Branching-weighted decision loss should predict RL performance across different training histories via its effect on the mixed-group rate.
3. **`pass@k` cannot durably improve for $k$ above the training group size $K$.** Group-based RL gets nonzero advantages mainly on prompts whose pass rate $q$ is high enough to hit a win inside $K$ tries (roughly $q \gtrsim 1/K$), while policy sharpening drains probability on harder prompts. The paper's $K = 8$ runs improving `pass@8` while stalling on `pass@16` are one slice, and sweeping $K$ tests this causally.
4. **The compute-optimal RL share reflects a marginal-return crossover.** Pretraining raises pass rates across all prompts, whereas RL converts pass rates mainly inside the mixed-reward range. Comparing their marginal gains in expected pass rate per FLOP explains why optimal RL share grows with pretraining scale. It also suggests stopping mid-training once domain adaptation's marginal gain on decision-weighted competence drops below RL's, rather than waiting for total loss to bottom out.
5. **Reinforcing wrong moves is partly a credit-assignment bug.** As Section 3.1 shows, the released chess worker keeps generating moves after a mistake and applies the failed completion's sequence-level negative advantage to post-error tokens conditioned on mismatched replies (60% of actions at horizon 6). Immediate termination or masking post-error tokens should reduce wrong-move reinforcement on `B3`–`B5` at matched compute.

## 3. What the released chess artifacts actually show

Before launching new RL training jobs, we tested as much of this picture as possible directly on the released puzzles, worker code, checkpoints, and published `pass@k` tables.

### 3.1 Chess puzzle depths and a credit-assignment bug in the RL worker

First, we checked whether real chess puzzles follow the $q = p^D$ and $M(q, K)$ formulas. [`paper_chess.py`](paper_chess.py) evaluates a controlled policy that plays the target move with probability $p = 0.6$ whenever at least two legal moves exist and always plays forced moves. We ran it across all 53,225 puzzles in the public [`chess-rl-data-balanced@022e7bbe`](https://huggingface.co/datasets/chess-pre-to-post/chess-rl-data-balanced/tree/022e7bbe9ff36b58299ec44f8da08f8324ef5330) dataset. Note that this balanced dataset tests puzzle structure and differs from the easier-skewed training mix used in the paper's own RL runs.

Every puzzle obeys the alternating move-line format, spanning 133,737 solver states across horizons 1 through 6, with only 469 forced single-move states. Three-seed empirical means at $p = 0.6$ and $K = 8$ match the exact predictions tightly:

| Horizon | Puzzles | Mean $D$ | Exact reward | Sampled reward | Exact mixed | Sampled mixed |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5,495 | 1.000 | 0.6000 | 0.5996 | 0.9825 | 0.9821 |
| 2 | 23,226 | 2.000 | 0.3600 | 0.3609 | 0.9716 | 0.9724 |
| 3 | 18,314 | 2.986 | 0.2181 | 0.2180 | 0.8589 | 0.8587 |
| 4 | 4,484 | 3.972 | 0.1321 | 0.1324 | 0.6757 | 0.6762 |
| 5 | 1,324 | 4.952 | 0.0805 | 0.0802 | 0.4860 | 0.4829 |
| 6 | 382 | 5.953 | 0.0482 | 0.0501 | 0.3253 | 0.3360 |

Forced moves are rare enough that mean decision depth $D$ tracks horizon $H$ closely. At horizon 6, a policy that is 60% accurate per move solves under 5% of puzzles and leaves two-thirds of its $K = 8$ groups with zero gradient signal. Modest pretraining gains therefore translate nonlinearly into RL signal.

Auditing the frozen released codebase ([`pavelslab-nyu/pre2post-chess@256e8b64`](https://github.com/pavelslab-nyu/pre2post-chess/tree/256e8b64d1c4b331e6d327c281169ce4959235c4)) then turned up a discrepancy. Although the paper describes ending an episode immediately after a wrong move (`strict_termination`), [`fsdp_workers.py`](https://github.com/pavelslab-nyu/pre2post-chess/blob/256e8b64d1c4b331e6d327c281169ce4959235c4/rl/verl/workers/fsdp_workers.py) pops the next recorded opponent reply whenever the model emits `<call_env>`, and [`reward_function_multiturn.py`](https://github.com/pavelslab-nyu/pre2post-chess/blob/256e8b64d1c4b331e6d327c281169ce4959235c4/rl/verl/reward_function_multiturn.py) grades the full sequence only afterward (`teacher_forced_reply_replay`).

For any fixed action plan with per-step accuracy $p_t$ (with $p_t = 1$ on forced single-move states), both protocols award 1 iff every move matches, so terminal rewards and mixed-group rates are identical. Episode lengths diverge sharply. Strict termination stops at the first mistake with expected length (taking the empty product at $t = 1$ to be 1):

```math
L_{\text{strict}} = \sum_{t=1}^{H} \prod_{j=1}^{t-1} p_j
```

Reply replay always collects all $H$ moves, adding $H - L_{\text{strict}}$ post-error moves after winning is already impossible. Feeding identical sampled $K \times H$ action plans to both environments isolates the rollout protocol with zero sampling noise:

![Stacked bars showing strict trajectory length and additional post-error actions under teacher-forced reply replay across puzzle horizons one through six.](figures/teacher_forced_reply_ablation.png)

> **Figure note:** Reply replay keeps generating through the full horizon after strict termination would have ended the episode. Percentages show the share of replay moves emitted after the first mistake.

| Horizon | Strict actions | Replay actions | Replay post-error actions |
| ---: | ---: | ---: | ---: |
| 1 | 1.0000 | 1.0000 | 0.0000 |
| 2 | 1.6000 | 2.0000 | 0.4000 |
| 3 | 1.9628 | 3.0000 | 1.0372 |
| 4 | 2.1813 | 4.0000 | 1.8187 |
| 5 | 2.3158 | 5.0000 | 2.6842 |
| 6 | 2.3925 | 6.0000 | 3.6075 |
| All puzzles | 1.7354 | 2.5127 | 0.7773 |

Across all puzzles, reply replay adds 44.8% more solver moves, with 30.9% of replay moves emitted after the first error and 60.1% at horizon 6. The released worker masks injected opponent replies from the loss while leaving subsequent model tokens active. Failed completions therefore assign sequence-level negative advantages to moves made after failure was already sealed, conditioned on an incoherent board history mixing a wrong solver move with an opponent reply from the reference line. Reward rates stay identical while token-level credit assignment is corrupted.

### 3.2 Testing teacher-forced pass-rate scoring across the chain-of-thought change

Next, we wanted a cheap way to estimate each checkpoint's pass-rate histogram without running $n = 16$ multi-turn rollouts on every checkpoint. Because opponent replies are injected rather than generated by the policy, a single teacher-forced forward pass in [`coordinate_eval.py`](coordinate_eval.py) computes the direct-move probability of emitting the exact solution line:

```math
q_{\text{direct}} = \exp(-\text{line NLL})
```

This quantity is computed from `line_nll` and labeled `reflex` in the scripts and plots. On 81-token pretrained models, `coordinate_eval.py` strips `<T>` from the prompt so the model scores moves directly, making $q_{\text{direct}} = q$ exact.

On 85-token SFT and RL checkpoints, however, prompts end in `<T>` and rollouts generate a long chain-of-thought trace before closing `</T>` and answering. Scoring moves right after `<T>` suppresses thinking completely and measures only direct-move accuracy, whereas rollouts marginalize over reasoning traces.

Comparing $q_{\text{direct}}$ against $n = 16$ multi-turn rollouts of the released step-1000 20m RL checkpoint on the 1,160 reconstructed `B1`–`B4` puzzles ([`qhat_validation.py`](qhat_validation.py)) shows how large that gap is:

| Subset | Direct-move $q_{\text{direct}}$ | Rollout pass rate | Spearman | Above one-sided 99.9% tail (`p < 1e-3`) |
| --- | ---: | ---: | ---: | ---: |
| All (`B1`–`B4`) | 0.020 | 0.208 | 0.57 | 35.9% |
| `B1` | 0.040 | 0.425 | 0.56 | 64.3% |
| `B4` | 0.008 | 0.035 | 0.28 | 10.1% |

Zero puzzles fall significantly below the binomial lower tail. Chain-of-thought thinking helps strictly in one direction, lifting mean accuracy ten-fold (0.020 to 0.208) even in a 20M-parameter model. Some puzzles with $q_{\text{direct}} \approx 10^{-7}$ reach 60% rollout accuracy, and rank correlation drops to 0.28 on `B4`. Note that the table tests the one-sided 99.9% upper tail (`p < 1e-3`), while the scatter plot below shades the two-sided 99% binomial envelope (0.5% to 99.5%).

![Scatter of empirical rollout pass rate against teacher-forced direct-move probability with the two-sided 99% binomial envelope, and the decile calibration curve an order of magnitude above the diagonal.](figures/qhat_validation_rl20m_a0400_step1000.png)

Tracking that same teacher-forced score across a checkpoint series shows why it breaks at the format change ([`transfer_shells.py`](transfer_shells.py)). Inspecting `20m_C_6p5e18_alpha0.400/final` reveals the 81-token vocabulary, confirming it is the pretrained base. No standalone SFT checkpoints were released, so the earliest post-SFT checkpoints are RL step 50 in `verl` and step 20 in `miles`.

We split all 1,480 reconstructed `B1`–`B5` puzzles by exact base $q$ into four initial-accuracy buckets: `saturated` ($\ge 0.9$, $n = 4$), `band` ($[0.05, 0.9)$, $n = 528$, base mixed-group rate 0.72), `cold` ($[10^{-3}, 0.05)$, $n = 633$), and `deep_cold` (below $10^{-3}$, $n = 315$):

| Metric | Pretrain base | RL 50 | RL 1000 | RL 5000 |
| --- | ---: | ---: | ---: | ---: |
| Total CE | 0.476 | 1.045 | 1.028 | 1.115 |
| Decision CE | 1.76 | 3.22 | 3.25 | 3.94 |
| Mean direct-move $q_{\text{direct}}$ | 0.099 | 0.010 | 0.016 | 0.012 |
| Mixed-group rate $M(q_{\text{direct}}, 8)$ | 0.306 | 0.066 | 0.091 | 0.070 |

`coordinate_eval.py` also computes `entropy_weighted_ce`, which jumps the same way because every teacher-forced direct-move loss inverts across the format switch. Crossing from the 81-token pretrained base to RL step 50 drops $q_{\text{direct}}$ by an order of magnitude—not because chess skill fell, but because the model now prefers entering a `<T>` thinking block instead of emitting a move immediately.

Inside RL, $q_{\text{direct}}$ moves non-monotonically. It ticks up slightly at step 1000 while published `pass@1` climbs, then late RL drains direct-move probability and pushes Decision CE from 3.25 to 3.94 by step 5000. By step 5000, median $\log_{10} q_{\text{direct}}$ sits roughly 1.5 to 2.2 decades below the base across the three main buckets (`cold` $\approx -1.55$, `band` $\approx -1.7$, `deep_cold` $\approx -2.2$), while the 4-puzzle `saturated` bucket drops by roughly 0.8 decades.

![Bucket medians of teacher-forced direct-move probability across the base-to-RL series falling across the format change, beside per-checkpoint histograms shifting left with a growing tail.](figures/transfer_shells_rl20m_a0400.png)

> **Figure note:** The plot titles `"Shell evolution"` and `"Reservoir histogram"` refer to the four initial-accuracy buckets (`deep_cold`, `cold`, `band`, `saturated`) and per-checkpoint $\log_{10} q_{\text{direct}}$ histograms. The dashed `"band threshold"` marks $\log_{10}(0.05)$.

Because these numbers measure direct moves rather than rollouts, they do not yet separate per-prompt learning from cross-prompt generalization. That requires sampled pass rates across multiple RL steps. What they settle immediately is a measurement rule: never compare direct-move and chain-of-thought checkpoints with teacher-forced loss. Post-SFT evaluation needs sampled rollouts or a split separating `<T>`-entry probability from move accuracy given direct output. That also makes chess SFT and RL share the chain-of-thought structure of math, so cheap proxies can be tested inside chess before touching OLMo-2. Recovering exact SFT step 0 requires training one local SFT checkpoint from the released `sft_v1_200m_90k` corpus.

### 3.3 Reading the pass-rate histogram directly from published `pass@k` curves

Since teacher forcing breaks on chain-of-thought models, we turned to an instrument that needs no forward passes at all: the paper's published `pass@k` curves for $k = 1, 4, 8, 16$. Because `pass@k` is a moment of the rollout pass-rate distribution,

```math
\text{pass@}k = 1 - \mathbb{E}\bigl[(1 - q)^k\bigr]
```

the published CSVs give a direct, model-free view of how RL and SFT move prompts across pass rates.

#### All 14 released $K = 8$ RL runs (`released_curve_analysis.py`)

Across all 14 released RL runs in `rl_curve_points.csv` (20m to 680m parameters, $\alpha \in [0.05, 1.0]$, all trained with GRPO group size $K = 8$), `pass@1` gains +0.02 to +0.09 from first to last eval step, while the median `pass@16 / pass@1` gain ratio is -0.05. Under conservative unpaired binomial SEs on the fixed eval set, 13 of 14 runs show no significant gain at $k = 16$. The lone exception above two SEs is the exact case Claim 3 predicts: the weakest-pretrained 200m model ($\alpha = 0.05$, gain +0.026), whose pass rates sit low enough that $K = 8$ mixed groups still overlap the range where `pass@16` responds.

The model-free difference between `pass@16` and `pass@8` sharpens the generalization test:

```math
\text{pass@}16 - \text{pass@}8 = \mathbb{E}\bigl[(1 - q)^8 - (1 - q)^{16}\bigr]
```

The kernel $(1 - q)^8 - (1 - q)^{16}$ peaks at $q^{\ast} = 1 - 2^{-1/8} \approx 0.083$, with half-maximum over roughly $q \in [0.02, 0.21]$. It measures the share of prompts solved within 16 tries but not 8, sitting right along the lower edge of the $K = 8$ mixed-reward range. Per-prompt RL drains this slice as those prompts get solved, whereas broad cross-prompt generalization from easier prompts would refill it from below. In the released runs, `pass@16 - pass@8` declines in 14 of 14 runs across every model size, bounding cross-prompt refill strictly below per-prompt drain through step 1000.

To visualize the full distribution, constrained non-negative least squares fits the four `pass@k` values to a 5-point pass-rate basis (`frozen = 0.0`, `deep_cold = 0.002`, `cold = 0.05`, `band = 0.3`, `saturated = 0.95`), distinct from `transfer_shells.py`'s cutoff buckets. On the 20m ($\alpha = 0.4$) run evaluated from step 450 to 1000, `saturated` climbs (~0.09 to 0.11), `cold` drains (~0.19 to 0.11), `band` holds steady (~0.21) as inflow balances solved prompts, and `deep_cold` stays flat (~0.52–0.56, with `frozen` at 0.0).

![Three panels: pass@k gain against k for every released run collapsing to zero at k=16, pass@16 minus pass@8 declining across training in all runs, and fitted 5-point histogram weights for the 20m alpha=0.4 run.](figures/released_curve_claim3.png)

> **Figure note:** Panel 3 (`"Shell evolution"` / `"deconvolved shell mass"`) plots the 5-point NNLS histogram weights for run `C6p5e18_20m_alpha0.400_beta0.008`, where the right edge of the title clips the final digit.

Published curves leave two limits. They stop at step 1000 before Claim 1's late bending appears, and four `pass@k` values only resolve coarse pass-rate bins, so the raw gain and `pass@16 - pass@8` curves remain the primary evidence.

#### SFT compute dose and the thinking format (`sft_dose_analysis.py`)

Applying the same `pass@k` analysis to `all_sft_models.csv` examines the closest existing sweep to mid-training: 8 pretrained bases trained at two SFT compute shares $\beta$ each, plus 19 bases carrying matched `thinking` and `nonthinking` SFT variants at identical base and dose.

As SFT compute $\beta$ increases, the fitted $K = 8$ mixed-group rate (labeled `contrast mass` in the plot) rises in 8 of 8 bases with median gain +0.18. Meanwhile, `pass@16 - pass@8` rises in all four 50m bases (smaller doses) and falls in 3 of 4 200m bases (larger doses), deepening monotonically with pretraining share from -0.008 at $\alpha = 0.2$ to -0.021 at $\alpha = 1.0$.

That sign flip is suggestive rather than proof of over-adaptation. `pass@16 - pass@8` can shrink either because `pass@8` caught up to a still-rising `pass@16` or because SFT narrowed diversity and stalled `pass@16`. `sft_dose_analysis.py` does not yet log `delta_pass_at_16` to separate those two paths directly. With only two doses per base and non-overlapping dose ranges across 50m and 200m, dose is also coupled with model size rather than tracing a within-base curve.

Comparing `thinking` against `nonthinking` at matched base and dose gives a much cleaner picture. On `pass@1`, the gap straddles zero (median +0.007, negative on 5 of 19 pairs including the lowest $\alpha$ bases). The largest gains (+0.07 to +0.09) land on the thin-SFT, high-compute 200m pairs closest to realistic mid-training. On `pass@16 - pass@8`, however, `thinking` beats `nonthinking` in 18 of 19 pairs (median +0.034), with the sole negative pair on the weakest 200m base.

At the SFT stage, chain-of-thought formatting buys little immediate `pass@1` accuracy. Its main effect is lifting more puzzles into the range solved within 16 tries, right where $K = 8$ RL picks them up next. Because `nonthinking` SFT checkpoints emit moves directly without `<T>`, they also provide a clean rollout-free target for checking `coordinate_eval.py` end to end against published `pass@k`.

![Three panels: fitted K=8 mixed-group rate rising with SFT dose in every base, pass@16 minus pass@8 rising for 50m bases and falling for 3 of 4 200m bases, and thinking-versus-nonthinking scatter positive in 18 of 19 pairs on pass@16 minus pass@8 while straddling zero on pass@1.](figures/sft_dose_response.png)

> **Figure note:** `"deconvolved contrast mass"` / `"RL-touchable mass"` (Panel 1) is the fitted $K = 8$ mixed-group rate, and `"sub-band tail"` (Panel 2) is `pass@16 - pass@8`. Panel 3 plots all four model sizes: orange = 50m, pink = 100m, green = 200m, and yellow = 680m. Panel 1's legend lists only the two sizes with multiple SFT doses.

## 4. Status of claims and open tests

| Claim | What we know so far | Decisive open test |
| --- | --- | --- |
| 1. Log-linear RL window | $q^2$ slope, $\sqrt{K}$ scaling, $1/q_0$ time doubling, and log-linear depth mixture verified analytically (`analytical_drift.py`). Steady sweep visible through step 1000 (`released_curve_analysis.py`). | Evaluate local step-5000 checkpoints for sub-log-linear bending past step 1000. |
| 2. Decision-weighted loss after mid-training | Direct-move $q_{\text{direct}}$ is exact on direct-move models but breaks across `<T>` (`qhat_validation.py`, `transfer_shells.py`). Interim `coordinate_eval.py` checks on the 5 released 50m checkpoints show `total_ce`, `decision_ce`, and `entropy_weighted_ce` all correlating near -0.91 with RL slope. | Calibrate near-SFT checkpoints, run the two-branch chess mid-training experiment, and test math proxies. |
| 3. `pass@k` flattening above $K$ | Confirmed observationally at $K = 8$ (13/14 runs flat at `pass@16`, `pass@16 - pass@8` drains in 14/14). | Causal GRPO sweep over $K = 4, 8, 32$ at matched compute. |
| 4. Compute crossover & mid-training stop rule | Released SFT sweep shows rising mixed-group rate (8/8), size-dependent `pass@16 - pass@8` sign flip (50m vs 200m), and 18/19 gains on `pass@16 - pass@8` from thinking format. | Log `delta_pass_at_16`, measure a within-base mid-training dose curve, and test RL curve crossing on the two-branch experiment. |
| 5. Reply-replay credit bug | Reply replay adds 44.8% solver moves overall and 60.1% post-error moves at horizon 6 while leaving terminal reward unchanged (`paper_chess.py`). | RL training ablation on `B3`–`B5`: strict termination vs reply replay vs post-error masking at matched compute. |

The remaining open tests fall into three stages, ordered so cheap measurement checks precede heavier training runs:

1. **Measurement checks:** Complete $n = 16$ rollouts on `B5` for the step-1000 RL checkpoint. Run `coordinate_eval.py` across all 25 released checkpoints while keeping 81-token pretraining and 85-token chain-of-thought formats separate. Test whether separating `<T>`-entry probability from direct-move accuracy tracks rollout pass rates at RL step 50 and on a locally trained SFT step-0 checkpoint from `sft_v1_200m_90k`. Independently check `coordinate_eval.py` with zero rollouts by predicting published `pass@k` on the released `nonthinking` SFT checkpoints.
2. **Causal chess experiments:** Train two continued-pretraining branches (generic vs domain-skewed) to matched total domain loss and test whether `entropy_weighted_ce` and mixed-group rate predict crossing GRPO curves. Evaluate step-5000 checkpoints for late bending and track per-decision Monte Carlo pass rates across RL steps to measure cross-prompt generalization. Sweep GRPO group size $K = 4, 8, 32$ at matched compute (Claim 3), and ablate strict termination, reply replay, and post-error token masking on `B3`–`B5` (Claim 5).
3. **Math transfer (planned):** Carry the validated decision-weighting proxy from chess to OLMo-2 mid-training on GSM8K and MATH, comparing answer-span loss, verifier-step entropy, and sampled `pass@n` histograms. No math code lives in this repository yet.

## 5. Running the sandbox, verification checks, and code map

### Commands that run out of the box

The tabular unique-path environment and analytical drift check need no external downloads:

```bash
python -m learnability_sandbox.train \
  --horizon 3 --initial_correct_probability 0.5 \
  --group_size 8 --groups_per_step 64 \
  --num_steps 200 --num_seeds 3 \
  --output results/learnability_h3.csv

python -m learnability_sandbox.analytical_drift
```

`train.py` uses Adam and group-centered policy gradient (mean-centered by default, or GRPO std-normalized via `--advantage_normalization std`), logging exact policy probabilities beside sampled group metrics.

### Commands requiring external released chess artifacts

Raw checkpoints, puzzle parquets, and published CSVs stay outside git under gitignored `data/`. Download the released datasets and checkpoints from the [`chess-pre-to-post`](https://huggingface.co/chess-pre-to-post) Hugging Face organization (including [`chess-rl-data-balanced`](https://huggingface.co/datasets/chess-pre-to-post/chess-rl-data-balanced)) and the [`pavelslab-nyu/pre2post-chess`](https://github.com/pavelslab-nyu/pre2post-chess) repository, then point the scripts at the local files:

```bash
python -m learnability_sandbox.paper_chess \
  --input_path /path/to/train_v4_dataset_balanced_multi_turn.parquet \
  --correct_probability 0.6 --group_size 8 --num_seeds 3 --protocol both \
  --output_path results/paper_chess_protocol_ablation_p06_k8.csv

# Default input_path expects data/chess_pre_to_post/collected_pre_to_post_data/*.csv
python -m learnability_sandbox.released_curve_analysis --input_path /path/to/rl_curve_points.csv
python -m learnability_sandbox.sft_dose_analysis --input_path /path/to/all_sft_models.csv
```

### Token-level parity and withheld test-set reconstruction

To keep checkpoints, prompts, rollouts, and scores exchangeable with the released chess pipeline, the sandbox implements the full token-level rollout loop alongside the abstract puzzle environment. Two scorers coexist deliberately in [`multi_turn.py`](multi_turn.py). The strict chess-board scorer (`board_verdict`) replays each turn's recorded move through `python-chess`, while `score_solver_sequence` preserves the original text-parsing scorer verbatim, including known bugs such as converting castling as White regardless of side to move. Any gap against published scores can therefore be measured directly.

Tokenizer verification against the frozen source is exhaustive. Our vendored [`lan_tokenizer.py`](lan_tokenizer.py) produces zero mismatches across all 53,225 training prompts, 80,512 recorded environment replies, and 2,000 evaluation sequences, and both vocabulary layouts (81-token pretrain and 85-token SFT/RL) match shipped `vocab.json` files byte for byte. The withheld 1,480-puzzle `B1`–`B5` test set is reconstructed in [`eval_puzzles.py`](eval_puzzles.py) by pairing released evaluation generation logs (where reply replay prints true opponent replies after `<call_env>`) with the open Lichess puzzle database. Local golden-fixture parity tests and pinned artifact manifests live alongside the downloaded artifacts outside git (`tests/` and `data/` are gitignored).

### Code map

- [`env.py`](env.py): analytical unique-path environment, exact metrics, and group-centered updates (`mean` or GRPO `std`).
- [`train.py`](train.py): multi-seed CLI for the analytical environment.
- [`analytical_drift.py`](analytical_drift.py): $q^2$ drift scaling, estimator speed ratios, time-to-50%, and depth-mixture log-linear sweep.
- [`chess_env.py`](chess_env.py): strict and teacher-forced chess puzzle environments and protocol registry.
- [`paper_chess.py`](paper_chess.py): paired controlled-policy calibration on the released puzzle dataset.
- [`lan_tokenizer.py`](lan_tokenizer.py): vendored LAN tokenizer, both vocabulary layouts, move rendering, and move grammar.
- [`multi_turn.py`](multi_turn.py): token-level multi-turn rollout state machine, reply protocols, strict board scorer, and original scorer port.
- [`puzzle_data.py`](puzzle_data.py): token-level puzzle data format (prompt + validated move line) and parquet loader.
- [`eval_puzzles.py`](eval_puzzles.py): reconstruction of the withheld `B1`–`B5` test panel from released eval logs and Lichess.
- [`evaluate_checkpoint.py`](evaluate_checkpoint.py): multi-turn `pass@k` evaluation of released checkpoints under either reply protocol.
- [`coordinate_eval.py`](coordinate_eval.py): per-puzzle total, decision, and $\log_2(b)$-weighted CE plus `line_nll`.
- [`qhat_validation.py`](qhat_validation.py): comparison of teacher-forced direct-move pass rates against sampled rollouts.
- [`transfer_shells.py`](transfer_shells.py): difficulty-bucket tracking of direct-move pass rates across checkpoints.
- [`released_curve_analysis.py`](released_curve_analysis.py): `pass@k` gain profiles, `pass@16 - pass@8` trends, and 5-point histogram fits on released RL curves.
- [`sft_dose_analysis.py`](sft_dose_analysis.py): SFT compute-dose and thinking-vs-nonthinking analysis.
- [`figures/`](figures/): published figures for the analytical and chess analyses.
