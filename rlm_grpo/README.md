# rlm_grpo

A standalone GRPO trainer for small Hugging Face causal LMs (0.5–0.6B) trained as Recursive Language Models (`RLM`, [arXiv:2512.24601](https://arxiv.org/abs/2512.24601)). Models run inside a persistent Python REPL and recursively call sub-instances of themselves to answer multi-paper evidence-extraction queries.

The other five packages in this repository use tiny models on synthetic tasks. `rlm_grpo` tests a credit-assignment problem that only appears when a real language model spawns its own multi-turn tool-use tree at rollout time.

## How one rollout tree works

On a multi-paper query, the root model acts as a coordinator writing Python ```` ```repl ```` blocks. In a typical episode, it inspects the available papers (`list_papers`, `search`, `get_paper_abstract`), dispatches child workers onto individual papers via `rlm_query` or `rlm_query_batched`, waits for each child to search its assigned paper (`extract_section`) and return verbatim quotes, and merges the evidence to finish with `FINAL` or `FINAL_VAR`. Because $\pi_\theta$ itself chooses which papers to read and how many children to spawn, tree depth and fan-out vary across prompts and even across the $G$ (`group_size`) rollouts of a single prompt.

## GRPO over recursive tool-use trees

Flat sequence GRPO breaks on dynamic rollout trees in either direction you try to force it. Concatenating root and child turns into one transcript treats child outputs as continuations of the root's context even though each child ran from its own paper prompt. Training children independently without the root cuts off credit to the coordinator turns that picked which papers to inspect and wrote the child prompts.

`rlm_grpo` keeps every generation boundary intact by storing each root turn and each child turn as an `RLMTrainingSegment` with its own prompt tokens, completion tokens, and old log-probabilities ($\log \pi_{\text{old}}$). It then links the tree through three rules in [`grpo.py`](grpo.py) and [`trainer.py`](trainer.py):

1. **Outcome-only root reward:** Only the root's final predicted evidence is scored, either by an OpenAI-compatible LLM judge (`gpt-4.1-nano` by default) or by `char_f1` against gold evidence spans. Avoiding intermediate heuristics leaves decomposition to the policy.
2. **Uniform tree advantage:** Root rewards across each prompt's $G$ trees are converted into group-relative GRPO advantages $A_i$, mean-centered and std-normalized by default via `--scale_rewards true`. Every segment inside a tree—root and child alike—inherits that tree's $A_i$. This avoids needing a process reward model, at the trade-off of noisy credit when one tree mixes helpful and unhelpful child calls.
3. **Tree-level loss weighting (`rlm_segment_weights`):** Each segment computes its own mean token-level clipped GRPO loss with Schulman $k_3$ KL penalty against $\pi_{\text{ref}}$:

```math
k_3 = \frac{\pi_{\text{ref}}}{\pi_\theta} - \log \frac{\pi_{\text{ref}}}{\pi_\theta} - 1, \qquad w_{\text{root}} = \frac{1}{N_{\text{root}}}, \qquad w_{\text{child}} = \frac{1}{M \cdot N_{\text{child}}}
```

Here $N_{\text{root}}$ is the number of root turns, $M \ge 1$ is the number of spawned child rollouts (when `--train_child_trajectories true`, the default), and $N_{\text{child}}$ is that child's own turn count. Segment losses are weighted and summed across trees before dividing by `num_trees`. Root turns in a tree always sum to weight 1.0, and all child turns across the $M$ children also sum to 1.0.

Without $1 / M$ child normalization, a tree that spawns eight children would exert eight times as much child gradient as one that spawns a single child. Notice one deliberate detail of the separate budgets: a tree that spawns zero children has total weight 1.0 (root only), while a tree that spawns one or more children has total weight 2.0 (1.0 root plus 1.0 across children).

## Default training setup

Out of the box, `RLMGRPOConfig` trains with 4-bit QLoRA (`use_peft=True`, `load_in_4bit=True`, `bf16=True`, `gradient_checkpointing=True`, `require_cuda=True`). It computes the $k_3$ KL penalty ($\beta = 0.01$, `--kl_coef 0.01`) against the base model $\pi_{\text{ref}}$ by temporarily disabling the LoRA adapter, and caps trees at `max_children=8` (`max_children_per_call=4`, `max_root_turns=10`, `max_child_turns=10`). Note that `update_epochs` defaults to 1, so importance ratios equal 1 and PPO/GRPO clipping only engages when you pass `--update_epochs > 1`. Benchmark runs are not logged here yet, and the commands below launch training on a single CUDA GPU.

## Install and usage

From the repository root (installs `transformers`, `datasets`, `accelerate`, `peft`, `bitsandbytes`, and `httpx` on top of the base dependencies):

```bash
pip install -e ".[rlm]"
```

Default run on `alphaXiv/multi-paper-synthetic` using the LLM judge:

```bash
export OPENAI_API_KEY=...

python -m rlm_grpo.cli \
  --model_name Qwen/Qwen2.5-0.5B-Instruct \
  --output_dir outputs/rlm-qwen25-05b \
  --group_size 4 \
  --train_batch_size 1 \
  --segment_micro_batch_size 1 \
  --max_steps 100
```

Common flag variants:

- **Qwen3 0.6B without thinking blocks:** `--model_name Qwen/Qwen3-0.6B --enable_thinking false --output_dir outputs/rlm-qwen3-06b`
- **Judge-free local reward:** `--reward_mode char_f1 --output_dir outputs/rlm-qwen25-05b-char-f1`
- **Local parquet dataset instead of Hugging Face:** `--train_file /path/to/train.parquet`
