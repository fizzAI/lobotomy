"""Register H-Net with the core checkpoint tools.

Importing this module has to stay cheap: the hooks import their own modules when called,
so ``import lobotomy.experiments`` does not pull in the H-Net model, generation, or export
code unless an H-Net checkpoint is actually used.
"""

from typing import Any

from lobotomy.modeling.checkpoint_family import CheckpointFamily

__all__ = ["HNET_FAMILY"]


def _matches(model_config: dict[str, Any]) -> bool:
    # H-Net stacks stages instead of repeating transformer blocks, so it is the only
    # family whose config carries this key.
    return "stages" in model_config


def _owns(config: Any) -> bool:
    from .config import HNetConfig

    return isinstance(config, HNetConfig)


def _load_config(model_config: dict[str, Any]):
    from .config import HNetConfig

    return HNetConfig.from_dict(model_config)


def _generation_module(checkpoint_dir, *, generation_config=None, dtype=None, **kwargs):
    from ..generate.hnet_generation_module import HNetGenerationModule

    return HNetGenerationModule.from_checkpoint(
        checkpoint_dir, generation_config=generation_config, dtype=dtype, **kwargs
    )


def _convert_to_hf(*args, **kwargs):
    from .export import convert_hnet_checkpoint

    return convert_hnet_checkpoint(*args, **kwargs)


HNET_FAMILY = CheckpointFamily(
    name="H-Net",
    matches=_matches,
    owns=_owns,
    load_config=_load_config,
    generation_module=_generation_module,
    convert_to_hf=_convert_to_hf,
)
