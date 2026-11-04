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
