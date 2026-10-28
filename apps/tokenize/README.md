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
Supported roles are `system`, `user`, and `assistant`. Their prefixes are
`<|im_system|>`, `<|im_human|>`, and `<|im_model|>`. Every message ends in
`<|im_end|>`. No BOS, EOS, default system prompt, or trailing assistant prompt is
inserted. Content whitespace is preserved except for reasoning-tag boundary newlines. Tool-message schemas are not supported.

`parse_reasoning_tags` defaults to False, leaving content unchanged. When True,
every assistant message must have exactly one leading `<think>...</think>` block
(optional whitespace may precede it). Those delimiters become `<|think|>` and
`<|think_end|>`. Parsing removes CR/LF newlines before the opening tag, at both
ends of the reasoning, and immediately after the closing tag. Internal line breaks,
spaces, indentation, and trailing answer whitespace are preserved. Missing, repeated, or
unclosed tags raise a contextual error. User and system text is never parsed for
reasoning tags. Control tokens are resolved from the tokenizer, validated, and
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
