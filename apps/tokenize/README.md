# Streaming chat tokenization

The tokenizer supports plain text (the default) and Python chat templating. For Dolci:

```sh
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

Add `--tokenize.max_examples=100 --tokenize.shuffle_buffer=0` for a small streaming
pilot. Streaming reads bounded Parquet batches, which can fetch more rows than the
requested output count. `--dry-run` prints configuration without fetching data.

Messages must be a nonempty list of objects with string `role` and `content` fields.
Supported roles are `system`, `user`, `assistant`, and `environment`/`tool`. Their prefixes are
`<|im_system|>`, `<|im_human|>`, `<|im_model|>`, and `<|im_tool_response|>`. Every message ends in
`<|im_end|>`. No BOS, EOS, default system prompt, or trailing assistant prompt is
inserted. Content whitespace is preserved except for reasoning-tag boundary newlines.

`parse_reasoning_tags` defaults to False, leaving content unchanged. When True,
every assistant message with text must have exactly one leading `<think>...</think>` block
(optional whitespace may precede it). Those delimiters become `<|think|>` and
`<|think_end|>`. Parsing removes CR/LF newlines before the opening tag, at both
ends of the reasoning, and immediately after the closing tag. Internal line breaks,
spaces, indentation, and trailing answer whitespace are preserved. Missing, repeated, or
unclosed tags cause the conversation to be skipped with a contextual warning. User and system text is never parsed for
reasoning tags. A call-only assistant message with null content needs no reasoning block.

Datasets that keep reasoning in a separate message field use
`--tokenize.templating.reasoning_field=NAME` instead of tag parsing. When set, each
assistant message's text in that field is wrapped in `<|think|>` and `<|think_end|>` and
placed before the message content, byte for byte: the field's own text is not rewritten,
and content is not searched for tags. A null or empty field means the message has no
reasoning; a value on any other role makes the conversation invalid. The two reasoning
options are alternatives, so setting both is a configuration error.
Control tokens are resolved from the tokenizer, validated, and
inserted directly as IDs; ordinary spans use the selected tokenizer backend.

One row becomes one document. Length limits include chat control tokens; oversized
conversations are skipped whole. There are no assistant-only masks: all content
and control tokens are training targets, subject to normal padding and next-token
handling. Output is raw token arrays, CSV conversation offsets, and JSON completion
markers. Markers fingerprint tokenizer contents and template settings; changes
require a new output prefix/version. Existing markers without the new fingerprint
also require a new prefix/version.

## Training with conversation boundaries

Use `NumpyDocumentSourceConfig(use_array_if_local=False, ...)` with the emitted
`.npy` files and keep their sibling `.csv.gz` files. This uses conversation offsets
for local and remote data. Feed those document sources into `PackingInstanceSource`
(or its config). The boundary setting is preserved when sources are split into
file groups and is part of the source fingerprint. Choose a training sequence
length large enough for the conversations you retained, or explicitly choose a
long-document policy.

Do not infer document boundaries by scanning `<|im_end|>`: it ends every message,
not every conversation. Legacy `NumpyDataset` modes that scan EOS for segmentation
or generate document lengths from EOS are not the supported conversation-aware
path for this output. Keep BOS unset. The tokenizer's original EOS metadata is
retained; it is not appended to chat data. For inference, configure the generation
stop ID explicitly to the tokenizer's `<|im_end|>` ID.

A bounded check of three dataset-viewer rows with the remote Rambley 16k tokenizer
produced 15,340, 1,941, and 22,815 tokens. All fit the default 32,768-token limit;
this is not an estimate of the full dataset's length distribution.


## Dolci Instruct and tool use

Both `allenai/Dolci-Instruct-SFT` and `allenai/Dolci-Instruct-SFT-Tool-Use` use the
same chat mode. Leave reasoning parsing disabled for these datasets:

```sh
uv run lobotomy-fizz-tokenize \
  --tokenize.dataset=allenai/Dolci-Instruct-SFT \
  --tokenize.split=train \
  --tokenize.templating.format=chat \
  --tokenize.templating.parse_reasoning_tags=False \
  --tokenize.dest=hf://buckets/glossia/pretokenized-datasets/train \
  --tokenize.label=dolci-instruct-sft \
  --tokenize.min_doc_tokens=128 \
  --tokenize.max_doc_tokens=32768 \
  --tokenize.shard_tokens=25000000 \
  --tokenize.num_workers=4 \
  --tokenize.shuffle_buffer=0 \
  --tokenize.version=v1-tiktoken-tools_128_32768 \
  --tokenize.tokenizer=glossia/Rambley-Tokenizer-v1-16k \
  --tokenize.tokenizer_backend=tiktoken
```

For the tool-only dataset, change the dataset to
`allenai/Dolci-Instruct-SFT-Tool-Use` and the label to `dolci-instruct-sft-tool-use`.
The full Instruct mixture already includes those tool examples.

Tool fields are handled automatically inside each message:

- `functions`: JSON-encoded tool definitions on system messages. Definitions are
  rendered with tool-name and argument tokens. Parameter types and examples occur
  only in definitions. Descriptions, nested schemas, required lists, defaults,
  enums, and other constraints are retained in token-delimited metadata.
- `function_calls`: Python-style named-argument calls on assistant messages,
  including null `content`. Calls are parsed without executing code. Multiple
  calls retain their order. The system prompt's XML protocol references are
  adapted to match the token protocol.
- `environment`/`tool`: responses are prefixed with `<|im_tool_response|>`.
  Content, including grouped results, is preserved exactly; result IDs or names
  absent from the source are not invented.

For example, `weather.forecast(city="Paris")` becomes:

```text
<|im_model|><|tool_call|><|tool_name|>weather.forecast<|tool_name_end|><|tool_arguments|><|tool_argument|><|tool_argument_name|>city<|tool_argument_name_end|><|tool_argument_value|>Paris<|tool_argument_value_end|><|tool_argument_end|><|tool_call_end|><|im_end|>
```

Calls have no type/example tokens and no JSON punctuation added around their
arguments. Nested objects contain nested argument blocks; arrays use argument
names `0`, `1`, etc. Empty containers have empty value spans. Scalars use their
text values (`true`, `false`, and `null` for booleans/null); the tool schema supplies
the types. Tool responses retain their original payloads, which may contain JSON.

The tokenizer must include `<|im_tool_response|>` and the tool/argument tokens.
Missing tokens cause a fatal configuration error when a tool row needs them. Plain chat remains
usable without the tool tokens. Unsupported executable expressions, positional
calls, malformed tool schemas, and invalid message contents cause the entire
conversation to be skipped. Warnings include the worker and source-row position;
the first ten failures and every thousandth failure are logged per worker. The
final summary includes a `skipped_invalid` count. Upload and tokenizer configuration
errors remain fatal.


## Resuming after interruption

Rerun with the same destination, prefix/version, worker count, tokenizer contents,
and formatting settings. Each worker resumes after its highest uploaded JSON
completion marker; token and CSV files are published before that marker. Unfinished
uploads and uncommitted buffered rows are retried. Completed shards are reused.

The worker now records the exact processed row at each shard boundary, including
when a shard ends partway through an encoding batch. Older versions could record
the end of the input batch instead; resuming from those old markers may skip the
remaining rows in that batch. The new code cannot reconstruct that missing position
from an old marker. Tokenizer/template fingerprint mismatches still reject resume;
use a new output version when changing the serialization or tokenizer.

If an updated checkout still imports older code from `site-packages`, follow the
[one-time workspace packaging migration](../../README.md#upgrading-an-existing-environment).
Earlier builds installed overlapping copies of internal packages. Reinstalling
only the tokenization package does not remove every copy. Normal workspace installs
now load source files directly; restart running workers after updating code.
