# RL fine-tuning

`lobotomy-rl` (also `python -m lobotomy.rl.train`) runs single-device
outcome-reward RL (GRPO, GSPO, DAPO) on inline environments, built on
`lobotomy.experiments.rl`.

```bash
uv run lobotomy-rl --help
uv run lobotomy-rl --trainer.save_folder=./rl-run --dry-run
uv run lobotomy-rl --trainer.save_folder=./rl-run \
    --env.type=addition --trainer.max_duration.value=200
```

By default, fresh runs use a small preset model with the byte tokenizer, which
runs offline on CPU. Real runs typically warm-start from a pretraining or SFT
checkpoint.

## Configuration

Settings use `--section.field=value` with `recipe.*` presets and native
`model.*`, `env.*`, `train_module.*`, and `trainer.*` overrides. `--dry-run`
prints the resolved experiment and parameter counts without loading weights,
tokenizers, or prompts (when `trainer.load_path` is set, only its `config.json`
is read to recover the architecture).

**Environment and algorithm**

| Setting | Example / values |
| --- | --- |
| Environment | `--env.type=addition` (default), `echo`, `instruct`, `ifrlvr`, `reward_model` |
| Environment options | `--env.num_prompts=512`, `--env.seed=1`, `--env.max_operand=999` |
| Chat formatting | `--env.chat=true` (renders prompts with the tokenizer's chat template) |
| Algorithm | `--train_module.algorithm=grpo` (default), `gspo`, `dapo` |
| KL penalty | `--train_module.kl_coef=0.0` (nonzero copies the initial policy as reference) |

**Model, optimization, and sampling**

| Setting | Example / values |
| --- | --- |
| Model shape (fresh runs) | `--recipe.model_shape=toy` (default), `10m` |
| Tokenizer (fresh runs) | `recipe.tokenizer=auto` (bytes), `bytes`, `dolma2`, `rambley` |
| Optimizer | `train_module.optim.type=adamw` (default), `muon`, ...; `train_module.optim.lr=1e-4` |
| Group / microbatch size | `--train_module.group_size=8`, `--train_module.microbatch_size=4` |
| Sequence / completion budget | `--train_module.max_sequence_length=512`, `--train_module.generation.max_new_tokens=128` |
| Sampling temperature | `--train_module.generation.temperature=1.0` |
| Rollout batch / reuse | `--trainer.rollout_prompt_batch_size=8`, `--trainer.updates_per_rollout=1` |

**Execution and logging**

| Setting | Example / values |
| --- | --- |
| Duration | `--trainer.max_duration.value=200` (steps only) |
| Precision | `recipe.precision=fp32` (default), `bf16-mixed` (parameters stay FP32) |
| Attention backend | `recipe.attention_backend=torch` (default), `flex`, `flash_2`, ... |
| Held-out eval | `--trainer.callbacks.rl_eval.eval_interval=50` (`0` disables) |
| Rollout logging | `--trainer.callbacks.rollout_logger.interval=10`, `.num_samples=2` |
| Checkpointing | `--trainer.callbacks.checkpointer.save_interval=100` |
| W&B | `--trainer.callbacks.wandb.enabled=true`, `.project=...`, `.name=...` |

DAPO additionally filters zero-variance prompt groups during sampling
(`--trainer.max_sampling_batches=10` bounds candidate batches per rollout) and
enables the overlong length penalty by default.

## Warm starts and resuming

`trainer.load_path` accepts a pretraining checkpoint, an RL checkpoint, or a
run folder containing step checkpoints. Architecture and tokenizer settings are
read from the checkpoint's `config.json`, so no model flags are needed:

```bash
uv run lobotomy-rl \
    --trainer.load_path=./pretrain-run/step8270 \
    --trainer.save_folder=./rl-run \
    --recipe.load_mode=continue \
    --env.type=addition --env.num_prompts=1024 \
    --train_module.optim.lr=1e-5
```

- `recipe.load_mode` controls what `load_path` restores: `continue` restores
  weights and optimizer state while resetting progress, `resume` also restores
  trainer progress and pending rollouts, and `weights` restores weights only.
- Existing checkpoints in `trainer.save_folder` are always resumed with full
  state, so rerunning the same command after an interruption continues where it
  left off. Increase `trainer.max_duration.value` to train further.
- Resuming requires the same environment settings, rewards, and objective;
  execution settings (batch sizes, attention backend) may change.
- Use a lower learning rate for large pretrained policies (`1e-4` is meant for
  the small fresh presets).

## Chat-templated policies

When `--env.chat=true`:

- Every prompt is rendered through the tokenizer's chat template with a
  generation prompt, so completions continue the assistant turn. Plain-text
  prompts are wrapped as a single user message; environments may also provide
  full `messages` lists.
- The tokenizer must define a chat template (chat SFT tokenizers do; base
  tokenizers like `dolma2` and `bytes` do not). Missing templates fail at
  startup.
- Reward functions receive decoded completion text with special tokens stripped,
  so template markers do not affect scores.
- The app probes the template to find the end-of-turn stop token. If the
  assistant turn ends with a special token other than EOS (for example,
  Rambley's `<[im_end]>`, ID 16021, rather than `<|eos|>`), it is merged into
  `generation.stop_token_ids` alongside any explicit stop IDs. Without this,
  completions would run to the full token budget.

Example (training an instruction-following model from a chat SFT checkpoint):

```bash
uv run lobotomy-rl \
    --trainer.load_path=./sft-run/step4000 \
    --trainer.save_folder=./ifeval-expert \
    --recipe.load_mode=continue \
    --env.type=instruct --env.chat=true --env.num_prompts=1024 \
    --train_module.optim.lr=1e-5
```

Note that `instruct` trains on synthetic verifiable formatting constraints
rather than the IFEval benchmark itself; evaluate on IFEval separately.

## Environments

An environment provides prompt records (`text` or `messages`, plus `metadata`
for reward functions; pre-tokenized `input_ids` pass through unchanged) and
weighted reward functions. The app tokenizes every record once, so environments
do not touch tokenizers. All environments sample deterministically from
`--env.seed` and hold out `--env.num_eval_prompts` prompts for evaluation.

Built-in environments:

- **`addition`**: prompts `"A + B ="`; rewards matching the last integer in the
  completion to the sum (`--env.max_operand` bounds operands).
- **`echo`**: prompts `"Repeat exactly: WORD"`; rewards stripped exact match
  (`--env.min_word_length`, `--env.max_word_length`).
- **`instruct`**: simple instructions with 1 to `--env.max_constraints`
  IFEval-style constraints (word counts, required keywords, case, ending
  phrases, JSON output). Rewards the fraction of constraints satisfied.
- **`ifrlvr`**: full IF-RLVR recipe (below).
- **`reward_model`**: dataset prompts scored by a Hugging Face
  sequence-classification reward model (below).

### IF-RLVR (`ifrlvr`)

Implements [Generalizing Verifiable Instruction Following](https://arxiv.org/abs/2507.02833):
appends 1 to `--env.max_constraints` compatible constraints to each instruction
and rewards the number satisfied.

- `lobotomy/rl/envs/if_constraints.py` implements 36 constraint types (IFEval
  constraints plus IFTrain additions such as word-once, exact letter counts,
  first/last word, verbatim copying, and palindromes). A conflict table prevents
  contradictory combinations; copying constraints are always used alone.
- Verification follows the Apache-2.0 semantics of `allenai/IFBench`, with two
  deviations: sentence counting uses a punctuation split instead of NLTK punkt,
  and case checks skip the `langdetect` English filter. `--env.loose=true`
  (default) also accepts IFEval's cleaned variants.

Prompt sources (`--env.source`):

| Source | Configuration |
| --- | --- |
| `synthetic` (default) | Built-in instruction topics (offline) |
| `prompts` | `--env.dataset=HF_ID --env.prompt_column=prompt` (string or message list) |
| `sft` | `--env.dataset=HF_ID --env.messages_column=messages` (keeps each conversation up to its first user message) |

Hugging Face sources stream the first `--env.pool_size` rows (default 4096);
use `--env.dataset_config=NAME` and `--env.split=NAME` to select subsets.
Constraints are appended to the prompt text (or inside the last user message for
chat records):

```bash
uv run lobotomy-rl \
    --trainer.load_path=./sft-run/step4000 --trainer.save_folder=./if-rlvr \
    --env.type=ifrlvr --env.source=sft --env.dataset=allenai/tulu-3-sft-mixture \
    --env.chat=true --env.max_constraints=4 --env.num_prompts=4096 \
    --train_module.optim.lr=5e-7 --train_module.group_size=16
```

The paper's headline settings are GRPO, temperature 1.0, 16 samples per prompt,
LR `5e-7`, and up to 5-6 constraints per prompt. Resuming requires identical
dataset contents (the prompt loader fingerprints the sampled records).

### Reward-model judging (`reward_model`)

Scores completions with a Hugging Face sequence classifier instead of rules.

- Prompts come from `--env.source=prompts` (default, `--env.prompt_column`) or
  `sft` (`--env.messages_column`, truncated at the first user message).
- `--env.model=HF_ID` is required and accepts any repo or local directory
  loadable by `AutoModelForSequenceClassification` (its tokenizer is loaded from
  the same path). The judge loads lazily on the first reward call, so
  `--dry-run` does not load weights.
- A single-output classifier returns its logit; a multi-output classifier
  returns the softmax expectation of the class index. (GRPO's within-group
  normalization makes absolute scale irrelevant.)
- Pairs are rendered with the judge tokenizer's chat template if present, or
  joined by a newline otherwise (`--env.use_chat_template=false` forces plain
  text). Message records require `--env.chat=true` so the policy renders them as
  chat too.
- `--env.batch_size` (default 8) and `--env.max_length` (default 2048) apply to
  judge inference only. The judge shares the same process and device memory as
  the policy.

```bash
uv run lobotomy-rl \
    --trainer.load_path=./sft-run/step4000 --trainer.save_folder=./rm-rl \
    --env.type=reward_model --env.model=trl-lib/Qwen2-0.5B-Reward \
    --env.dataset=allenai/tulu-3-sft-mixture --env.source=sft \
    --env.chat=true --env.num_prompts=4096 \
    --train_module.optim.lr=5e-7 --train_module.group_size=16
```

Reward-model scores are not comparable across different judges and can correlate
with length or style; evaluate checkpoints on your target benchmark.

## Adding an environment

Create a module in `lobotomy/rl/envs/`, subclass `EnvConfig`, register it, and
import the module in `lobotomy/rl/envs/__init__.py`:

```python
from dataclasses import dataclass

from lobotomy.experiments.rl import RewardBatch, RewardSpec

from .base import EnvConfig, Environment


def length_reward(batch: RewardBatch) -> list[float]:
    return [
        float(len(c.split()) == int(m["words"]))
        for c, m in zip(batch.completions, batch.metadata, strict=True)
    ]


@EnvConfig.register("word_count")
@dataclass
class WordCountConfig(EnvConfig):
    words: int = 5

    def build(self) -> Environment:
        record = {
            "text": f"Write exactly {self.words} words.\n",
            "metadata": {"words": self.words},
        }
        return Environment(
            train_prompts=[dict(record) for _ in range(self.num_prompts)],
            rewards=[RewardSpec("length", length_reward)],
        )
```

Select it with `--env.type=word_count` and override fields with `--env.words=7`.
Prompts longer than `train_module.max_sequence_length - train_module.generation.max_new_tokens`
are dropped at startup with a warning (the run fails only if no training prompt
fits). Reward functions receive a `RewardBatch` (decoded prompts and
completions, token IDs, metadata, termination reasons) and must return one
finite float per completion.

## Scope

`lobotomy-rl` is single-process and single-device. On-policy distillation (which
uses a separate teacher model) lives in `lobotomy.experiments.opd`.
