# RL fine-tuning

Single-device outcome-reward RL (GRPO, GSPO, DAPO) on inline environments, built on
`lobotomy.experiments.rl`. From the repository root:

```bash
python -m lobotomy.rl.train --help
python -m lobotomy.rl.train --trainer.save_folder=./rl-run --dry-run
python -m lobotomy.rl.train --trainer.save_folder=./rl-run \
    --env.type=addition --trainer.max_duration.value=200
```

With the package installed, the `lobotomy-rl` entry point is equivalent. The default
fresh model is a small preset with the byte tokenizer, so the command above runs
offline on CPU. Real runs warm-start from a pretraining checkpoint (below).

## Configuration

All settings use `--section.field=value`; only `--help` and `--dry-run` are procedural
flags, as in the pretrain app. Typed `recipe.*` fields select coordinated presets.
Native `model.*`, `env.*`, `train_module.*`, and `trainer.*` fields tune the constructed
experiment. Recipe defaults and type selection happen first; native overrides follow;
dependent values are then derived and validated, and explicit conflicts fail.
`--dry-run` prints the resolved experiment and parameter counts without loading
weights, tokenizer files, or prompts (a checkpoint's `config.json` is read when
`trainer.load_path` is set, to recover its architecture).

| Choice | Configuration |
| --- | --- |
| Environment | `--env.type=addition` (default), `echo`, `instruct`, `ifrlvr`, or `reward_model`; fields like `--env.num_prompts=512`, `--env.seed=1`, `--env.max_operand=999` |
| Chat formatting | `--env.chat=true` renders prompts through the tokenizer's chat template |
| Algorithm | `--train_module.algorithm=grpo` (default), `gspo`, or `dapo` |
| Model shape (fresh runs) | `--recipe.model_shape=toy` (default) or `--recipe.model_shape=10m` |
| Tokenizer (fresh runs) | `--recipe.tokenizer=auto` (bytes), `bytes`, `dolma2`, or `rambley` |
| Optimizer | `--train_module.optim.type=adamw` (default), `muon`, ...; `--train_module.optim.lr=1e-4` |
| Scheduler | `--train_module.scheduler.type=cos_with_warmup`, `--train_module.scheduler.warmup=10` |
| Group size / microbatch | `--train_module.group_size=8`, `--train_module.microbatch_size=4` |
| Context / completion budget | `--train_module.max_sequence_length=512`, `--train_module.generation.max_new_tokens=128` |
| Sampling temperature | `--train_module.generation.temperature=1.0` |
| KL penalty | `--train_module.kl_coef=0.0` (copies the initial policy as reference when nonzero) |
| Prompts per rollout / reuse | `--trainer.rollout_prompt_batch_size=8`, `--trainer.updates_per_rollout=1` |
| Duration | `--trainer.max_duration.value=200` (steps only) |
| Precision | `--recipe.precision=fp32` (default) or `bf16-mixed`; parameters stay FP32 |
| Attention backend | `--recipe.attention_backend=torch` (default), `flex`, `flash_2`, ... |
| Held-out eval | `--trainer.callbacks.rl_eval.eval_interval=50` (0 disables) |
| Rollout text logging | `--trainer.callbacks.rollout_logger.interval=10`, `.num_samples=2` |
| Checkpoint interval | `--trainer.callbacks.checkpointer.save_interval=100` |
| W&B | `--trainer.callbacks.wandb.enabled=true`, `.project=...`, `.name=...` |

DAPO additionally filters zero-variance prompt groups during sampling
(`--trainer.max_sampling_batches=10` bounds the candidate batches per rollout) and
enables the overlong length penalty by default.

## Warm starts and resuming

`trainer.load_path` accepts a pretrain or RL checkpoint (or a run folder containing
step checkpoints). The architecture and tokenizer are recovered from the checkpoint's
`config.json`, so no model flags are needed:

```bash
python -m lobotomy.rl.train \
    --trainer.load_path=./pretrain-run/step8270 \
    --trainer.save_folder=./rl-run \
    --recipe.load_mode=continue \
    --env.type=addition --env.num_prompts=1024 \
    --train_module.optim.lr=1e-5
```

`recipe.load_mode` controls loading from `load_path`: `continue` restores weights and
optimizer but resets progress, `resume` also restores trainer progress and pending
rollouts, and `weights` restores weights only. Checkpoints in the save folder are
always resumed with full state, so rerunning the same command after an interruption
continues the run; raise `trainer.max_duration.value` to train further. Resuming
requires the same environment settings, rewards, and objective; execution settings
(batch sizes, attention backend) may change.

Lower the learning rate for large pretrained policies; the `1e-4` default suits the
small fresh presets.

## Chat-templated policies

`--env.chat=true` renders every prompt through the tokenizer's chat template with a
generation prompt, so completions continue the assistant turn exactly as in chat
fine-tuning. Plain-text prompts are wrapped as one user message; environments may also
supply full `messages` lists. The tokenizer must provide a chat template, which chat
fine-tunes' tokenizers do and base tokenizers (dolma2, bytes) do not; a missing template
fails at startup with a clear error. Reward functions see decoded completion text with
special tokens removed, so template markers never affect scores.

To train an instruction-following expert from a chat SFT checkpoint:

```bash
python -m lobotomy.rl.train \
    --trainer.load_path=./sft-run/step4000 \
    --trainer.save_folder=./ifeval-expert \
    --recipe.load_mode=continue \
    --env.type=instruct --env.chat=true --env.num_prompts=1024 \
    --train_module.optim.lr=1e-5
```

With `env.chat=true`, the app also derives the template's end-of-turn stop token: it
renders a probe conversation and, when the assistant turn ends in a special token other
than EOS, adds it to `generation.stop_token_ids`. Rambley's template, for example, ends
turns with `<|im_end|>` (16021) rather than `<|eos|>` (16001); without that stop token,
completions would run past the turn boundary to the full budget. Explicit
`generation.stop_token_ids` are kept and merged with the derived one. The `instruct`
environment trains the skills IFEval measures (verifiable formatting constraints) on
synthetic instructions; it is not the benchmark itself, so evaluate the resulting
checkpoint on IFEval separately.

## Environments

An environment supplies prompt records and weighted reward functions that score decoded
completions. Records hold `text` (a plain prompt) or `messages` (chat messages), plus
`metadata` the rewards read; pre-tokenized `input_ids` records pass through unchanged.
The app tokenizes every record once, so environments never handle tokenizers. Built-in
choices:

- `addition`: prompts `"A + B ="`; the `correct` reward checks the last integer in the
  completion against the sum. `--env.max_operand` bounds the operands.
- `echo`: prompts `"Repeat exactly: WORD"`; the `exact` reward checks stripped equality.
  `--env.min_word_length` and `--env.max_word_length` bound the generated words.
- `instruct`: simple instructions with 1 to `--env.max_constraints` IFEval-style
  constraints (exact/bounded word counts, required keywords, lowercase-only, ending
  phrases, JSON output). The `constraints` reward is the fraction satisfied, giving
  partial credit without a judge model.
- `ifrlvr`: the full IF-RLVR recipe (below): 36 verifiable constraint types from the
  IFEval and IFTrain taxonomies, real or synthetic prompts, and the paper's summed
  constraint reward.
- `reward_model`: prompts from a prompt or chat dataset, scored by a Hugging Face
  sequence-classification reward model instead of a rule (below).

All sample deterministically from `--env.seed` and hold out `--env.num_eval_prompts`
prompts for the eval callback.

### IF-RLVR (`ifrlvr`)

Implements the training recipe of [Generalizing Verifiable Instruction Following](https://arxiv.org/abs/2507.02833)
(IF-RLVR): append 1 to `--env.max_constraints` mutually compatible constraints to an
instruction, and reward the number satisfied (the paper's instance reward with unit
weights). The taxonomy in `envs/if_constraints.py` covers 36 types: the IFEval classics
(keyword existence/frequency/forbidden words, letter frequency, word/sentence/paragraph
counts, JSON, titles, highlights, bullets, sections, postscripts, placeholders, case,
ending phrases, quotation, no-comma, repeat-prompt) plus IFTrain constraints (word-once,
exclude-a-word-from-the-prompt, exact letter counts, newline paragraphs, first/last word
of the response and of each sentence, verbatim copying, no-dots/no-exclamation,
all-unique words, same first/last word, square-bracketed words, palindromes). A conflict
table excludes contradictory combinations; copying constraints are always solo.
Verification follows the Apache-2.0 semantics released in `allenai/IFBench`, with two
documented deviations: sentence counting approximates nltk punkt with a punctuation
split, and case checks skip the langdetect English gate. `--env.loose=true` (default)
also accepts IFEval's cleaned variants (trimmed first/last lines, removed markdown stars).

Prompts come from `--env.source`:

| Source | Configuration |
| --- | --- |
| `synthetic` (default) | Built-in instruction topics; fully offline |
| `prompts` | `--env.dataset=HF_ID --env.prompt_column=prompt` (a string or message list) |
| `sft` | `--env.dataset=HF_ID --env.messages_column=messages`; each conversation is kept up to and including its first user message, dropping later turns |

HF sources stream the first `--env.pool_size` rows (default 4096) and sample from them
deterministically; use `--env.dataset_config=NAME` and `--env.split=NAME` for subsets and
splits. Constraints are appended to the prompt text, or inside the last user message when
the record carries chat messages, so `--env.chat=true` keeps them in-turn. Examples:

```bash
# SFT conversations (Tülu-style), chat-templated policy
python -m lobotomy.rl.train \
    --trainer.load_path=./sft-run/step4000 --trainer.save_folder=./if-rlvr \
    --env.type=ifrlvr --env.source=sft --env.dataset=allenai/tulu-3-sft-mixture \
    --env.chat=true --env.max_constraints=4 --env.num_prompts=4096 \
    --train_module.optim.lr=5e-7 --train_module.group_size=16

# A prompt dataset with a plain instruction column
python -m lobotomy.rl.train \
    --trainer.save_folder=./if-rlvr-alpaca \
    --env.type=ifrlvr --env.source=prompts \
    --env.dataset=tatsu-lab/alpaca --env.prompt_column=instruction
```

The paper's headline settings are GRPO with temperature 1, 16 samples per prompt
(`--train_module.group_size=16`), learning rate 5e-7, and up to 5-6 constraints per
prompt; larger constraint combinations generalized better than single constraints.
Resuming requires the same dataset contents: the prompt loader fingerprints the sampled
records, so a changed dataset revision fails the resume check rather than silently
training on different prompts.

### Reward-model judging (`reward_model`)

Scores rollouts with a Hugging Face sequence classifier instead of a verifiable rule,
which is ordinary outcome-reward RL with a learned reward model. Prompts come from a
dataset in the same two shapes IF-RLVR accepts:

| Source | Configuration |
| --- | --- |
| `prompts` (default) | `--env.dataset=HF_ID --env.prompt_column=prompt` (a string or message list) |
| `sft` | `--env.dataset=HF_ID --env.messages_column=messages`; each conversation is kept up to and including its first user message |

`--env.model=HF_ID` is required and names any repository or local directory that
`AutoModelForSequenceClassification` can load; the judge's tokenizer is read from the
same place. The judge loads on the first reward call rather than at startup, so
`--dry-run` reads no weights. A single-output classifier contributes its logit; a
multi-output classifier contributes the softmax expectation of the class index, which is
the positive-class probability when there are two labels. GRPO's within-group
normalization makes the scale irrelevant.

Each pair renders through the judge tokenizer's chat template when it has one, with the
dataset messages as the leading turns; otherwise the prompt and completion are joined by
a newline. Templated pairs are tokenized without extra special tokens, matching
`apply_chat_template`, so a template that renders BOS does not receive a second one.
`--env.use_chat_template=false` forces the plain form. Message records need
`--env.chat=true` so the policy renders them too. `--env.batch_size` (default 8) and
`--env.max_length` (default 2048) apply to judge inference only; `--env.device=auto`
follows the training device. The judge shares the process and device with the policy,
so size it against the same memory budget.

```bash
# Score Tülu-style conversations with a small sequence-classification reward model
python -m lobotomy.rl.train \
    --trainer.load_path=./sft-run/step4000 --trainer.save_folder=./rm-rl \
    --env.type=reward_model --env.model=trl-lib/Qwen2-0.5B-Reward \
    --env.dataset=allenai/tulu-3-sft-mixture --env.source=sft \
    --env.chat=true --env.num_prompts=4096 \
    --train_module.optim.lr=5e-7 --train_module.group_size=16
```

A reward model's scores are not comparable across models, and a judge can reward length
or style that merely correlates with its labels; evaluate the checkpoint on the
task you care about rather than on reward alone.

### Adding an environment

Create a module in `lobotomy/rl/envs/`, subclass `EnvConfig`, register it, and import
the module in `lobotomy/rl/envs/__init__.py`. Nothing else in the app changes:

```python
from dataclasses import dataclass

from lobotomy.experiments.rl import RewardBatch, RewardSpec

from .base import EnvConfig, Environment


def length_reward(batch: RewardBatch) -> list[float]:
    return [float(len(c.split()) == int(m["words"])) for c, m in zip(batch.completions, batch.metadata, strict=True)]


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

The new environment is selected with `env.type=word_count` and tuned with
`env.words=7` (as dotted overrides, like every other setting). Prompts longer than
`train_module.max_sequence_length` minus `train_module.generation.max_new_tokens` are
dropped at startup with a warning; the run fails only if no training prompt fits.
Reward functions receive a `RewardBatch` with decoded prompts and completions, token
IDs, metadata, and termination reasons, and return one finite score per completion.

## Scope

Runs are single-process and single-device, like the underlying experiment. On-policy
distillation (OPD) is a separate objective with a teacher model; use
`lobotomy.experiments.opd` for it.
