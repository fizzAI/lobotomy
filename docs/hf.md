# Hugging Face checkpoints

The `hf` app converts between native lobotomy checkpoints and Hugging Face
model directories:

- `lobotomy-export-hf`: convert a native distributed checkpoint into a
  Hugging Face model directory (wrapper around `lobotomy.modeling.nn.hf`; also
  `python -m lobotomy.hf.export_to_hf`).
- `python -m lobotomy.hf.convert_checkpoint_from_hf`: import a Hugging Face
  checkpoint as a native (OLMo Core-style) checkpoint.
- `python -m lobotomy.hf.merge_hf_checkpoints`: merge or interpolate Hugging
  Face checkpoints.
- `python -m lobotomy.hf.upload_checkpoint_to_hf`: publish a checkpoint
  directory to the Hugging Face Hub.

Add `--help` to any command for its options.

## Export

Export a saved training step:

```bash
lobotomy-export-hf \
  hf://buckets/allura-forge/rambley-v2-50m-ckpts/10m-v4.1/step2500 \
  --output-dir=./exports/rambley-v4.1 --max-sequence-length=2048
```

Export uses the `rambley_v2` architecture for default pre-norm blocks, with or
without Full or Block attention residuals, headwise or elementwise gates, and
learned attention sinks. RoPE/HoPE, Q/K normalization, sliding windows, SwiGLU
clamping, and residual scales are recorded per layer, so variants share one
modeling file. The export includes standalone `rambley_v2.py` modeling code and
preserves learned depth queries, key scales, gates, sink biases, and tied
embeddings. MTP checkpoints retain all auxiliary weights and custom block
settings, though ordinary inference does not execute those modules. Context
extension settings (the original HoPE cutoff, per-layer PI/YaRN parameters,
magnitude scaling) are retained, so keep inference settings identical to
continued pretraining. Hyperconnection export supports the `gated_residual` and
`identity_hc` presets only.

Validation compares the exported model against the original weights using SDPA.
The training-only `residual_dtype` override is disabled during conversion;
`--dtype=bfloat16` selects BF16 weights and inference activations.
`--no-validate` skips the check.

Load and generate with Transformers (OLMo Core and FlashAttention are not
needed):

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

path = "./exports/rambley-v4.1"
model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, dtype="auto")
tokenizer = AutoTokenizer.from_pretrained(path)
inputs = tokenizer("Hello!", return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=64)
```

## VHA export forms

VHA models with Rambley v2 pre-norm blocks export in four representations:

| `--vha-export` | What it keeps |
| --- | --- |
| `unfolded` (default) | The physical query projection, premix, and postmix |
| `fold-premix` | Folds the query expansion; keeps postmix (supports attention gating) |
| `fold-postmix` | Folds the output mixing; keeps premix (supports QKV clipping) |
| `folded` | Absorbs both; requires no clipping or attention gating |

All four use the portable Rambley v2 model and require `trust_remote_code=True`
when loading. VHA export does not support hybrid models or dynamic
convolutions. The dry-run's folded parameter estimate is a hypothetical GQA
equivalent; export the unfolded form or recount before submitting folded
weights under a parameter budget.
