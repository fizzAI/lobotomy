# HF

Hugging Face checkpoint tools for lobotomy.

- `lobotomy-export-hf`: convert a native distributed checkpoint into a Hugging Face
  model directory (wrapper around `lobotomy.modeling.nn.hf`; also runnable as
  `python -m lobotomy.hf.export_to_hf`).
- `python -m lobotomy.hf.convert_checkpoint_from_hf`: import a Hugging Face checkpoint
  as a native (OLMo Core-style) checkpoint.
- `python -m lobotomy.hf.convert_checkpoint_to_hf`: convert a native checkpoint to
  Hugging Face format (low-level helper used by `lobotomy-export-hf`).
- `python -m lobotomy.hf.merge_hf_checkpoints`: merge or interpolate Hugging Face
  checkpoints.
- `python -m lobotomy.hf.upload_checkpoint_to_hf`: publish a checkpoint directory to
  the Hugging Face Hub.

Add `--help` to any command for its options.

VHA models with Rambley v2 pre-norm blocks can be exported in four representations:

```bash
lobotomy-export-hf /path/to/checkpoint -o /path/to/hf --vha-export unfolded
lobotomy-export-hf /path/to/checkpoint -o /path/to/hf --vha-export fold-premix
lobotomy-export-hf /path/to/checkpoint -o /path/to/hf --vha-export fold-postmix
lobotomy-export-hf /path/to/checkpoint -o /path/to/hf --vha-export folded
```

`unfolded` is the default and keeps the physical query projection, premix, and postmix
in the standalone HF model. `fold-premix` folds the query expansion and keeps postmix,
supporting attention gating. `fold-postmix` folds the output mixing and keeps premix,
supporting QKV clipping. `folded` absorbs both operations and requires no clipping or
attention gating. All four use the portable Rambley v2 model and require
`trust_remote_code=True` when loading. VHA export does not currently support MoE,
hybrid models, or dynamic convolutions.
