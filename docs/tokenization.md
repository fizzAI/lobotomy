# Tokenization

`lobotomy-fizz-tokenize` (also
`python -m lobotomy.tokenize.tokenize_hf_stream`) streams a Hugging Face dataset
and publishes tokenized shards. All settings live under `tokenize.*`;
`--help` lists defaults and `--dry-run` validates without loading the dataset,
the tokenizer, or the destination.

```bash
uv run lobotomy-fizz-tokenize \
  --tokenize.dataset=mlfoundations/dclm-baseline-1.0-parquet \
  --tokenize.tokenizer=allenai/dolma2-tokenizer \
  --tokenize.dest=./tokenized \
  '--tokenize.text_fields=[text]' \
  --tokenize.num_workers=4 \
  --tokenize.store_sample=false
```

Streaming reads bounded Parquet batches, which can fetch more rows than the
requested output count. `--tokenize.max_examples=100 --tokenize.shuffle_buffer=0`
makes a small streaming pilot. A local dataset directory works wherever a
dataset name does.

## Chat templating

`--tokenize.templating.format=chat` renders conversations with Python chat
templating instead of plain text:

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

Messages must be a nonempty list of objects with string `role` and `content`
fields. Supported roles are `system`, `user`, `assistant`, and
`environment`/`tool`, with prefixes `<|im_system|>`, `<|im_human|>`,
`<|im_model|>`, and `<|im_tool_response|>`. Every message ends in the
end-of-turn token (written `<[im_end]>` in these docs; its literal spelling
contains `im` followed by `end` in angle brackets). No BOS, EOS, default system
prompt, or trailing assistant prompt is inserted. Content whitespace is
preserved except for reasoning-tag boundary newlines.

### Reasoning tags

`parse_reasoning_tags` defaults to False, leaving content unchanged. When True,
every assistant message with text must have exactly one leading
`<think>...</think>` block (optional whitespace may precede it), and those
delimiters become `<|think|>` and `<|think_end|>`. Parsing removes CR/LF
newlines before the opening tag, at both ends of the reasoning, and immediately
after the closing tag; internal line breaks, indentation, and trailing answer
whitespace are preserved. Missing, repeated, or unclosed tags skip the
conversation with a contextual warning. User and system text is never parsed.
A call-only assistant message with null content needs no reasoning block.

### Reasoning field

Datasets that keep reasoning in a separate message field use
`--tokenize.templating.reasoning_field=NAME` instead of tag parsing. Each
assistant message's text in that field is wrapped in `<|think|>` and
`<|think_end|>` and placed before the message content, byte for byte. A null or
empty field means no reasoning; a value on any other role makes the
conversation invalid. Tag parsing and the reasoning field are alternatives;
setting both is a configuration error.

Control tokens are resolved from the tokenizer, validated, and inserted as IDs
directly; ordinary spans use the selected tokenizer backend.

### Tool calls

Tool fields are handled automatically inside each message:

- `functions`: JSON-encoded tool definitions on system messages, rendered with
  tool-name and argument tokens. Parameter types and examples appear only in
  definitions; descriptions, nested schemas, required lists, defaults, enums,
  and other constraints are kept in token-delimited metadata.
- `function_calls`: Python-style named-argument calls on assistant messages
  (including null `content`), parsed without executing code. Multiple calls keep
  their order, and the system prompt's XML protocol references are adapted to
  the token protocol.
- `environment`/`tool`: responses are prefixed with `<|im_tool_response|>`;
  content is preserved exactly.

For example, `weather.forecast(city="Paris")` becomes:

```text
<|im_model|><|tool_call|><|tool_name|>weather.forecast<|tool_name_end|><|tool_arguments|><|tool_argument|><|tool_argument_name|>city<|tool_argument_name_end|><|tool_argument_value|>Paris<|tool_argument_value_end|><|tool_argument_end|><|tool_call_end|><[im_end]>
```

Calls add no type/example tokens and no JSON punctuation. Nested objects contain
nested argument blocks; arrays use argument names `0`, `1`, and so on; empty
containers have empty value spans; scalars use their text values (`true`,
`false`, `null`). Tool responses keep their original payloads.

The tokenizer must include `<|im_tool_response|>` and the tool/argument tokens;
a tool row missing them is a fatal configuration error, while plain chat works
without them. Unsupported expressions, positional calls, malformed schemas, and
invalid message contents skip the conversation. Warnings include the worker and
source-row position (the first ten failures and every thousandth failure per
worker); the final summary includes a `skipped_invalid` count. Upload and
tokenizer configuration errors remain fatal.

## Output format and training

One row becomes one document. Length limits include chat control tokens;
oversized conversations are skipped whole. There are no assistant-only masks:
all content and control tokens are training targets. Output is raw token arrays,
CSV conversation offsets, and JSON completion markers that fingerprint tokenizer
contents and template settings. Changing either requires a new output
prefix/version.

Train on the output with `NumpyDocumentSourceConfig(use_array_if_local=False, ...)`
and keep the sibling `.csv.gz` files, so conversation offsets work for local and
remote data. Feed those sources into `PackingInstanceSource`; the boundary
setting survives splitting into file groups and is part of the source
fingerprint. Choose a training sequence length large enough for the
conversations you kept, or set an explicit long-document policy.

Do not infer document boundaries by scanning the end-of-turn token: it ends
every message, not every conversation. Legacy `NumpyDataset` modes that scan EOS
for segmentation are not the conversation-aware path for this output. Keep BOS
unset; the tokenizer's original EOS metadata is retained but not appended to
chat data. For inference, set the generation stop ID to the tokenizer's
end-of-turn ID explicitly.

## Resuming after interruption

Rerun with the same destination, prefix/version, worker count, tokenizer
contents, and formatting settings. Each worker resumes after its highest
uploaded JSON completion marker; token and CSV files are published before that
marker, unfinished uploads and uncommitted rows are retried, and completed
shards are reused. The worker records the exact processed row at each shard
boundary. Markers from older versions may record the end of an input batch
instead, and the missing position cannot be reconstructed from them.
Tokenizer/template fingerprint mismatches reject resume; use a new output
version when changing serialization or the tokenizer.

If an updated checkout still imports older code from `site-packages`, follow the
[environment upgrade](install.md#upgrading-an-existing-environment) steps and
restart running workers.
