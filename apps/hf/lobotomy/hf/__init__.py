"""Hugging Face checkpoint tools for lobotomy.

Scripts:
- ``lobotomy.hf.export_to_hf``: convert a native distributed checkpoint to a Hugging
  Face model directory (also exposed as the ``lobotomy-export-hf`` command).
- ``lobotomy.hf.convert_checkpoint_from_hf`` / ``convert_checkpoint_to_hf``:
  Hugging Face <-> native checkpoint conversion.
- ``lobotomy.hf.merge_hf_checkpoints``: merge or interpolate Hugging Face checkpoints.
- ``lobotomy.hf.upload_checkpoint_to_hf``: publish a checkpoint to the Hugging Face Hub.
"""

__all__ = [
    "export_to_hf",
    "convert_checkpoint_from_hf",
    "convert_checkpoint_to_hf",
    "merge_hf_checkpoints",
    "upload_checkpoint_to_hf",
]
