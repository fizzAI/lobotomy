# Hugging Face checkpoints

The `hf` app converts between native lobotomy checkpoints and Hugging Face
model directories:

- `lobotomy-export-hf` (or `python -m lobotomy.hf.export_to_hf`): export a
  native distributed checkpoint to a Hugging Face model directory (wraps
  `lobotomy.modeling.nn.hf`).
- `python -m lobotomy.hf.convert_checkpoint_from_hf`: import a Hugging Face
  checkpoint as a native (OLMo Core-style) checkpoint.
- `python -m lobotomy.hf.merge_hf_checkpoints`: merge or interpolate Hugging
  Face checkpoints.
- `python -m lobotomy.hf.upload_checkpoint_to_hf`: upload a checkpoint directory
  to the Hugging Face Hub.

Pass `--help` to any command to see all options.

## Exporting a checkpoint

```bash
lobotomy-export-hf \
  hf://buckets/allura-forge/rambley-v2-50m-ckpts/10m-v4.1/step2500 \
  --output-dir=./exports/rambley-v4.1 --max-sequence-length=2048
```

Export details:

- Uses the standalone `rambley_v2` architecture (`rambley_v2.py` is bundled in
  the output directory) for default pre-norm blocks, with or without Full/Block
  attention residuals, headwise or elementwise gates, and learned attention
  sinks.
- Per-layer RoPE/HoPE, Q/K normalization, sliding windows, SwiGLU clamping,
  residual scales, learned depth queries, key scales, gates, sink biases, and
  tied embeddings are preserved.
- Looped checkpoints retain their prelude/loop/coda partition; the exported
  config sets `default_loop_count` to the first configured loop count, and each
  loop iteration keeps independent KV state during generation. Loop residual
  gates are not supported by export.
- MTP checkpoints retain their auxiliary weights and block settings (ordinary
  inference does not run the MTP modules).
- Context-extension settings (original HoPE cutoff, per-layer PI/YaRN
  parameters, magnitude scaling) are preserved; keep inference settings aligned
  with continued pretraining.
- For hyperconnections, only the `gated_residual` and `identity_hc` presets are
  supported.
- Export validates the converted model against the original weights using SDPA
  (`--no-validate` skips validation). The training-only `residual_dtype`
  override is disabled during conversion; use `--dtype=bfloat16` for BF16
  weights and inference activations.

Load and run with `transformers` (OLMo Core and FlashAttention are not
required):

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

path = "./exports/rambley-v4.1"
model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, dtype="auto")
tokenizer = AutoTokenizer.from_pretrained(path)

inputs = tokenizer("Hello!", return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=64)
```

## VHA export modes

Virtual head attention (VHA) models with Rambley v2 pre-norm blocks support
four `--vha-export` modes:

| `--vha-export` | Representation |
| --- | --- |
| `unfolded` (default) | Keeps the physical query projection, premix, and postmix |
| `fold-premix` | Folds query expansion; keeps postmix (supports attention gating) |
| `fold-postmix` | Folds output mixing; keeps premix (supports QKV clipping) |
| `folded` | Folds both; requires no QKV clipping or attention gating |

All four modes use the portable Rambley v2 model and require
`trust_remote_code=True`. VHA export does not support hybrid models or dynamic
convolutions. Remember that `--dry-run`'s folded parameter count is a
hypothetical GQA equivalent; export unfolded or recount parameters before
submitting folded weights against a strict parameter budget.
