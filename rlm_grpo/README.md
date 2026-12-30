# rlm_grpo

A standalone GRPO trainer for small Hugging Face causal LMs (0.5–0.6B) that use a persistent Python REPL and recursively dispatch child instances of themselves to solve multi-paper evidence-extraction queries.

While the other five packages in this repository focus on small toy environments, `rlm_grpo` tests a credit-assignment problem that only appears when a real language model controls its own execution graph. During a rollout on a multi-paper context, the root coordinator writes Python blocks (`list_papers`, `search`, `get_paper_abstract`) and invokes `rlm_query` or `rlm_query_batched` to spawn child workers that inspect individual papers (`extract_section`) and return exact verbatim substrings before the root finishes with `FINAL` or `FINAL_VAR`. Because the model itself decides which papers to inspect and how many children to spawn, rollout topology varies dynamically across prompts and even across the `group_size` rollouts of a single prompt.

## Tree-aware GRPO credit propagation

Standard flat GRPO assumes every rollout is a single linear sequence, and both naive ways of shoehorning a rollout tree into flat GRPO break credit structure. Concatenating root and child generations into one long transcript treats child outputs as continuations of the root's context even though each child ran from its own sub-prompt. Conversely, training child rollouts independently against the root score severs credit to the root coordinator turns that chose which papers to inspect and wrote the child prompts in the first place.

`rlm_grpo` preserves the tree's true generation boundaries by storing every root turn and every child turn as a separate `RLMTrainingSegment` carrying its own prompt tokens and old log-probabilities, while linking all of them back to the root outcome through three coupled rules.

First, only the root's final predicted evidence is verified, either by an OpenAI-compatible LLM judge (`gpt-4.1-nano` by default) or by `char_f1` against gold evidence spans. Scoring only the final root output avoids hand-specifying intermediate REPL heuristics or importing a noisy learned process verifier, leaving problem decomposition to the policy.

Second, within each prompt's group of `group_size` independent rollout trees, root rewards are converted into group-relative GRPO advantages (mean-centered, and optionally std-normalized via `--scale_rewards`). Every segment inside a tree, root and child alike, inherits that tree's root advantage: uniform credit across all turns that jointly produced the final answer.

Third, per-segment clipped GRPO losses (each averaged over its own generated tokens) are weighted by `rlm_segment_weights` in [`grpo.py`](grpo.py) and averaged over all rollout trees (`num_trees`):

- Root turns each receive weight $1 / N_{\text{root}}$, so the root trajectory always sums to 1.
- When `--train_child_trajectories` is enabled and a tree spawns $M$ child rollouts, each child receives total weight $1 / M$, split evenly across its own turns ($1 / (M \cdot N_{\text{child}})$), so all child turns in that tree also sum to 1.

Without the $1 / M$ child-count normalization, a prompt whose rollout happened to spawn eight children would exert eight times as much child gradient as one that spawned a single child, letting branching accidents dominate the batch update. Normalizing root and child gradient budgets separately keeps each tree's optimization weight stable across highly variable topologies.

## Install

From the repository root:

```bash
pip install -e ".[rlm]"
```

The `rlm` extra installs `transformers`, `datasets`, `accelerate`, `peft`, `bitsandbytes`, and `httpx` on top of the base dependencies.

## Usage

Default run using an OpenAI-compatible judge over the question, gold evidence, and predicted evidence:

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

Qwen3 0.6B with `<think>` disabled:

```bash
python -m rlm_grpo.cli \
  --model_name Qwen/Qwen3-0.6B \
  --enable_thinking false \
  --output_dir outputs/rlm-qwen3-06b \
  --group_size 4 \
  --train_batch_size 1 \
  --segment_micro_batch_size 1 \
  --max_steps 100
```

Judge-free run scoring predicted evidence spans directly with character F1:

```bash
python -m rlm_grpo.cli \
  --model_name Qwen/Qwen2.5-0.5B-Instruct \
  --reward_mode char_f1 \
  --output_dir outputs/rlm-qwen25-05b-char-f1
```

The default dataset is `alphaXiv/multi-paper-synthetic`. To train on a local parquet file instead:

```bash
python -m rlm_grpo.cli \
  --train_file /path/to/train.parquet \
  --model_name Qwen/Qwen2.5-0.5B-Instruct
```
