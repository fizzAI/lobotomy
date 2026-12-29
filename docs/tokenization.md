# Tokenization

`lobotomy-fizz-tokenize` (also `python -m lobotomy.tokenize.tokenize_hf_stream`)
streams a Hugging Face dataset (or local dataset directory) and writes
tokenized shards.

All settings live under `tokenize.*`. Use `--help` to list defaults and
`--dry-run` to validate a configuration without loading the dataset, tokenizer,
or destination.

```bash
uv run lobotomy-fizz-tokenize \
  --tokenize.dataset=mlfoundations/dclm-baseline-1.0-parquet \
  --tokenize.tokenizer=allenai/dolma2-tokenizer \
  --tokenize.dest=./tokenized \
  '--tokenize.text_fields=[text]' \
  --tokenize.num_workers=4 \
  --tokenize.store_sample=false
```

A parquet reader allocates a whole row group to produce its first row, so the run
logs the largest sampled row group and an estimate of per-worker memory before
it starts, and warns when `--tokenize.num_workers` does not fit. That cost comes
from the source layout: `--tokenize.parquet_batch_size` controls only how many
rows are yielded per batch, and cannot reduce it. For a quick test run, use
`--tokenize.max_examples=100`.

The tokenizer shuffles the order of source files, seeded by `--tokenize.seed`,
rather than buffering documents. `--tokenize.shuffle_files=false` keeps the
source order. Documents are not shuffled within a file, because that would make
resuming require replaying the buffered window.

## Chat templating

Set `--tokenize.templating.format=chat` to format conversations instead of
plain text:

```bash
uv run lobotomy-fizz-tokenize \
  --tokenize.dataset=allenai/Dolci-Think-SFT-32B \
  --tokenize.tokenizer=glossia/Rambley-Tokenizer-v1-16k \
  --tokenize.templating.format=chat \
  --tokenize.templating.messages_field=messages \
  --tokenize.templating.parse_reasoning_tags=True \
  --tokenize.dest=./tokenized \
  --tokenize.label=dolci-think-sft-32b \
  --tokenize.version=v0.1
```

Each row's messages field must be a non-empty list of objects with string
`role` and `content` fields.

| Role | Prefix token |
| --- | --- |
| `system` | `<|im_system|>` |
| `user` | `<|im_human|>` |
| `assistant` | `<|im_model|>` |
| `environment` / `tool` | `<|im_tool_response|>` |

- Every message ends with the end-of-turn token (written `<[im_end]>` in this
  document; its literal spelling is `im` followed by `end` in angle brackets).
- No BOS, EOS, default system prompt, or trailing assistant prompt is added.
- Content whitespace is preserved, except for newlines at reasoning-tag
  boundaries.
- Control tokens are resolved from the tokenizer, validated, and inserted
  directly as token IDs; ordinary text is tokenized with the selected backend.

### Reasoning tags vs. reasoning field

You can represent assistant reasoning in one of two ways (setting both is a
configuration error):

- **Inline tags (`--tokenize.templating.parse_reasoning_tags=True`)**:
  Disabled by default. When enabled, every assistant message with text must
  begin with a single `<think>...</think>` block (optional leading whitespace is
  allowed). The tags are replaced with `<|think|>` and `<|think_end|>`. CR/LF
  newlines before the opening tag, at both ends of the reasoning body, and
  immediately after the closing tag are stripped; internal line breaks,
  indentation, and trailing answer whitespace are kept. Missing, repeated, or
  unclosed tags skip the conversation with a warning. User and system messages
  are never parsed, and call-only assistant messages with `null` content do not
  need a reasoning block.
- **Separate field (`--tokenize.templating.reasoning_field=NAME`)**:
  Wraps each assistant message's text from that field in `<|think|>` and
  `<|think_end|>` and prepends it byte-for-byte before the message content. A
  `null` or empty value means no reasoning. A non-empty value on any
  non-assistant role marks the conversation invalid.

### Tool calls

Tool-related fields on messages are formatted automatically:

- **`functions`** (on `system` messages): JSON-encoded tool definitions,
  rendered with tool-name and argument tokens. Parameter types and examples
  appear only in definitions; descriptions, nested schemas, required lists,
  defaults, enums, and other constraints are kept in token-delimited metadata.
- **`function_calls`** (on `assistant` messages, including those with `null`
  content): Python-style named-argument calls, parsed without executing code.
  Multiple calls preserve their order, and XML protocol references in the system
  prompt are adapted to the token protocol.
- **`environment` / `tool` messages**: prefixed with `<|im_tool_response|>` with
  their original payload preserved.

For example, `weather.forecast(city="Paris")` renders as:

```text
<|im_model|><|tool_call|><|tool_name|>weather.forecast<|tool_name_end|><|tool_arguments|><|tool_argument|><|tool_argument_name|>city<|tool_argument_name_end|><|tool_argument_value|>Paris<|tool_argument_value_end|><|tool_argument_end|><|tool_call_end|><[im_end]>
```

Tool calls omit type/example tokens and JSON punctuation. Nested objects use
nested argument blocks, arrays use argument names `0`, `1`, and so on, empty
containers have empty value spans, and scalars use their text values (`true`,
`false`, `null`).

**Error handling:**

- Plain chat does not require tool tokens, but encountering a tool row when the
  tokenizer lacks `<|im_tool_response|>` or the tool/argument tokens is a fatal
  configuration error. Upload and tokenizer configuration errors are also fatal.
- Unsupported expressions, positional calls, malformed schemas, and invalid
  message contents skip the conversation. Warnings log the worker and source-row
  position for the first 10 failures and every 1,000th failure per worker, and
  the final summary reports `skipped_invalid`.

## Image tokenization

Set `--tokenize.image_field` to a column containing an HF image object, image
bytes, a local image path, or an image URL. The fields in `--tokenize.text_fields`
provide the caption/prompt, joined with `--tokenize.join_fields_with` as usual.
Each document is encoded as:

```text
[caption tokens][padding token][image tokens][eos token]
```

The image field is tokenized with
[`TencentARC/Open-MAGVIT2-Tokenizer-16384-Pretrain`](https://huggingface.co/TencentARC/Open-MAGVIT2-Tokenizer-16384-Pretrain).
Images are converted to RGB, resized so the short side is 256, center-cropped to
256x256, and encoded into a 16x16 grid (256 tokens) of Open-MAGVIT2 codebook
indices. Code `i` is written as the text tokenizer's `<|image_iiiii|>` token
(for example, `glossia/Rambley-Image-LM-Tokenizer-v1-32k` uses
`<|image_00000|>`..`<|image_16383|>` at IDs 16384..32767). The separator uses
the tokenizer's padding token ID.

The image column may be an HF image column (`struct<bytes, path>`) or a URL
string:

```bash
uv run lobotomy-fizz-tokenize \
  --tokenize.dataset=Spawning/PD12M \
  '--tokenize.text_fields=[caption]' \
  --tokenize.image_field=url \
  --tokenize.tokenizer=glossia/Rambley-Image-LM-Tokenizer-v1-32k \
  --tokenize.dest=./tokenized \
  --tokenize.label=pd12m --tokenize.max_examples=100

uv run lobotomy-fizz-tokenize \
  --tokenize.dataset=LucasFang/FLUX-Reason-6M \
  '--tokenize.text_fields=[caption_detail]' \
  --tokenize.image_field=image \
  --tokenize.tokenizer=glossia/Rambley-Image-LM-Tokenizer-v1-32k \
  --tokenize.dest=./tokenized \
  --tokenize.label=flux-reason-6m --tokenize.max_examples=100
```

Images that cannot be downloaded or decoded are skipped and counted in
`skipped_invalid`; the rest of the run continues. `--tokenize.image_batch_size`
controls how many images are encoded together (default 16),
`--tokenize.image_fetch_workers` controls concurrent URL fetches (default 8),
and `--tokenize.image_device` selects the torch device (default `auto`). Use
`--tokenize.image_tokenizer` to point at a local checkpoint file or directory
instead of downloading from Hugging Face. Image tokenization requires plain text
mode, not chat templating.

## Output format and training

Each input row becomes one document. Length limits include chat control tokens,
and oversized conversations are skipped whole. There are no assistant-only loss
masks: all content and control tokens are training targets.

The tokenizer writes:

- Raw token arrays (`.npy`, headerless)
- Sibling `.csv.gz` files with conversation byte/token offsets
- JSON completion markers fingerprinting the tokenizer contents and template
  settings

To train on chat output:

1. Use `NumpyDocumentSourceConfig(use_array_if_local=False, ...)` and keep the
   sibling `.csv.gz` files alongside the shards so conversation offsets work for
   both local and remote storage.
2. Pass those sources to `PackingInstanceSource`. The boundary setting survives
   splitting into file groups and is included in the source fingerprint.
3. Choose a sequence length large enough for the conversations you kept, or
   configure an explicit long-document policy.

Do **not** infer document boundaries by scanning for the end-of-turn token: it
terminates every message, not every conversation. Legacy `NumpyDataset` modes
that segment on EOS are not conversation-aware for this output. Leave BOS unset;
the tokenizer's original EOS metadata is retained but not appended to chat data.
For inference, set the generation stop token ID to the tokenizer's end-of-turn
ID explicitly.

## Resuming after interruption

Rerun the same command with the same destination, prefix/version, worker count,
tokenizer contents, and templating settings.

- Each worker resumes after its highest uploaded JSON completion marker, from
the source cursor (file index, row offset, and rows consumed) that the marker
records.
- Token and CSV files are uploaded before the completion marker, so completed
shards are reused and unfinished uploads or uncommitted rows are retried.
- Markers written by the previous document-order reader are rejected; to resume
one of those runs, use the code revision that created it.
- Changing the tokenizer or template settings fails the fingerprint check; use a
  new output prefix or version instead.
