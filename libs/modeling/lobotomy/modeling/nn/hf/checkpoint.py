import logging
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from huggingface_hub import repo_exists
from torch.distributed.tensor import DTensor, distribute_tensor
from transformers import AutoModelForCausalLM, AutoTokenizer

from lobotomy.io import clear_directory, copy_dir, file_exists, is_url
from lobotomy.io.aliases import PathOrStr
from lobotomy.modeling.doc_utils import beta_feature
from lobotomy.modeling.nn.attention import (
    AttentionBackendName,
    AttentionConfig,
    AttentionType,
    VirtualHeadAttention,
)
from lobotomy.modeling.nn.hf.config import (
    get_hf_config,
    get_hybrid_hf_config,
    get_hybrid_layer_types,
)
from lobotomy.modeling.nn.hf.convert import (
    convert_hybrid_state_to_hf,
    convert_state_from_hf,
    convert_state_to_hf,
)
from lobotomy.modeling.nn.transformer.config import TransformerBlockConfig
from lobotomy.modeling.nn.transformer.model import Transformer
from lobotomy.runtime.distributed import barrier, get_fs_local_rank, get_full_tensor
from lobotomy.runtime.dtypes import DType

from .vha import fold_virtual_attention

try:
    from accelerate import init_empty_weights
except ImportError:

    @contextmanager
    def init_empty_weights(include_buffers: bool = False) -> Generator[None, None, None]:
        del include_buffers
        log.warning("accelerate not installed, will initialize weights.")
        yield None


log = logging.getLogger(__name__)


def prepare_block_for_hf_conversion(
    block_label: str,
    block_config: TransformerBlockConfig,
    *,
    device: torch.device | None,
    validation_device: torch.device | None,
    validate: bool,
    supports_non_attention_mixers: bool = False,
) -> tuple[torch.device | None, torch.device | None]:
    """Rewrite one block's attention config so the model can be built and validated.

    Both directions of an HF conversion need the same rewrite: fused attention needs a
    flash backend on a GPU, and forcing the torch backend makes validation much less
    likely to fail. Shared here so a new attention mode is rejected or accepted in one
    place rather than two that can drift.

    :param device: The device to build the model on, promoted to CUDA for fused attention.
    :param validation_device: The device to validate on, promoted the same way.
    :param validate: Whether the caller will validate the converted state dict.
    :param supports_non_attention_mixers: Whether the caller can convert blocks whose
        sequence mixer is not attention, such as a hybrid GDN model. When false, such a
        block is an error instead of a block to skip.
    :returns: The device pair to build and validate on.
    :raises NotImplementedError: For an unsupported sequence mixer or dynamic convolution.
    """
    attention_config = block_config.sequence_mixer
    if not isinstance(attention_config, AttentionConfig):
        if not supports_non_attention_mixers:
            raise NotImplementedError(
                f"Block {block_label} has an unsupported sequence mixing config: {attention_config}"
            )
        log.info(
            "Block %s uses non-attention sequence mixer (%s), skipping attention backend override",
            block_label,
            type(attention_config).__name__,
        )
        return device, validation_device
    if attention_config.dynamic_conv is not None:
        raise NotImplementedError(
            f"HF conversion does not yet support dynamic convolution in {block_label}"
        )
    if attention_config.name == AttentionType.fused:
        backend = attention_config.backend
        assert backend in (
            AttentionBackendName.flash_2,
            AttentionBackendName.flash_3,
        ), "flash_2 or flash_3 backend is expected for fused attention"

        try:
            backend.assert_supported()
            log.info(
                "Fused attention requires flash attention for %s, using GPU and %s backend for "
                "conversion and validation",
                block_label,
                backend,
            )
            device = torch.device("cuda")
            validation_device = torch.device("cuda")
            attention_config.backend = backend
        except RuntimeError as e:
            raise RuntimeError(
                f"Fused attention requires a flash attention backend for {block_label}, but "
                f"{backend} is not supported"
            ) from e

    elif validate and attention_config.backend != AttentionBackendName.torch:
        backend_name = attention_config.backend.name if attention_config.backend else "None"
        log.info(
            "Overriding attention backend from %s to torch for %s conversion and validation to "
            "make validation less likely to fail.",
            backend_name,
            block_label,
        )
        attention_config.backend = AttentionBackendName.torch

    return device, validation_device


@beta_feature
def load_hf_model(
    model_name_or_path: PathOrStr,
    model_state_dict: dict[str, Any],
    *,
    revision: str = "main",
    model_id: str | None = None,
    num_embeddings: int | None = None,
    process_group: dist.ProcessGroup | None = None,
    work_dir: PathOrStr | None = None,
    trust_remote_code: bool = False,
):
    """
    Loads an OLMo Core model state dict using a model in Hugging Face transformers format.

    :param model_name_or_path: The name of a model in HF Hub or the path to a model saved in HF
        format.
    :param model_state_dict: The OLMo Core model state dict in which to load HF state.
    :param revision: If ``model_name_or_path`` is the id of a model in HF Hub, then this is the
        revision (branch) of that model. Defaults to "main".
    :param model_id: Deprecated, model-specific mappings are now determined by the model
        architecture, in :mod:`lobotomy.modeling.nn.hf.convert`
    :param num_embeddings: The number of embeddings in the OLMo Core model being loaded into,
        defaults to the number of embeddings in the HF model.
    :param process_group: The process group to use for distributed communication.
    :param work_dir: A local directory that can be used for holding temporary state. Required when
        downloading a model from a cloud directory.
    :param trust_remote_code: Allow loading custom HF modeling code, including Rambley v2 exports.
    """
    del model_id

    work_dir = f"{work_dir}/hf-tmp" if work_dir is not None else None

    if is_url(model_name_or_path):
        log.warning(
            "Model id or path provided is a remote Hugging Face directory. This may not be "
            "suitable for unshared file systems."
        )
        assert work_dir is not None
        assert (
            file_exists(f"{model_name_or_path}/generation_config.json")
            or file_exists(f"{model_name_or_path}/model.safetensors.index.json")
            or file_exists(f"{model_name_or_path}/model.safetensors")
            or file_exists(f"{model_name_or_path}/pytorch_model.bin")
        )

        # Download model to local FS
        if get_fs_local_rank() == 0:
            copy_dir(model_name_or_path, work_dir)
        barrier(group=process_group)
    elif Path(model_name_or_path).is_dir():
        assert (
            file_exists(f"{model_name_or_path}/generation_config.json")
            or file_exists(f"{model_name_or_path}/model.safetensors.index.json")
            or file_exists(f"{model_name_or_path}/model.safetensors")
            or file_exists(f"{model_name_or_path}/pytorch_model.bin")
        )
    elif repo_exists(str(model_name_or_path)):
        log.warning(
            "Model id or path provided is a Hugging Face model id. This may not be suitable for "
            "unshared file systems."
        )
    else:
        raise NotImplementedError

    # Warm up the HF local cache by downloading the model on just local rank 0
    if get_fs_local_rank() == 0:
        hf_model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, revision=revision, trust_remote_code=trust_remote_code
        )
        del hf_model
    barrier(group=process_group)

    hf_model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path, revision=revision, trust_remote_code=trust_remote_code
    )
    log.info("Loaded hf model: %s", hf_model)
    hf_model.resize_token_embeddings(num_embeddings)

    converted_state_dict: dict[str, torch.Tensor] = convert_state_from_hf(
        hf_model.config,
        hf_model.state_dict(),
        model_type=getattr(hf_model.config, "model_type", None),
    )

    for key in sorted(converted_state_dict.keys()):
        state = converted_state_dict[key]
        olmo_core_state = model_state_dict[key]
        if isinstance(olmo_core_state, DTensor):
            olmo_core_state = distribute_tensor(
                state, olmo_core_state.device_mesh, olmo_core_state.placements
            )
        else:
            olmo_core_state = state

        model_state_dict[key] = olmo_core_state

    if work_dir:
        clear_directory(work_dir)


@beta_feature
def save_hf_model(
    save_dir: PathOrStr,
    model_state_dict: dict[str, Any],
    model: Transformer,
    huggingface_tokenizer: AutoTokenizer | None = None,
    *,
    dtype: DType | None = None,
    vocab_size: int | None = None,
    process_group: dist.ProcessGroup | None = None,
    work_dir: PathOrStr | None = None,
    save_overwrite: bool = False,
    vha_export: str = "unfolded",
):
    """
    Saves an OLMo Core model state dict in Hugging Face transformers format.

    :param save_dir: Directory in which to save model.
    :param model_state_dict: The OLMo Core model state dict being saved in HF format.
    :param dtype: The torch dtype that model weights should be saved as.
    :param vocab_size: The size of the vocab, defaults to the number of embeddings in the OLMo
        Core model.
    :param process_group: The process group to use for distributed communication.
    :param work_dir: A local directory that can be used for holding temporary state. Required when
        downloading a model from a cloud directory.
    :param save_overwrite: Overwrite existing files in ``save_dir``.
    :param vha_export: Use ``unfolded``, ``fold-premix``, ``fold-postmix``, or ``folded``.
    """

    hf_config = get_hf_config(model, vha_export=vha_export)

    model_state_dict = {key: get_full_tensor(state) for key, state in model_state_dict.items()}
    if vha_export in ("folded", "fold-premix", "fold-postmix"):
        model_state_dict = fold_virtual_attention(
            model,
            model_state_dict,
            fold_premix=vha_export in ("folded", "fold-premix"),
            fold_postmix=vha_export in ("folded", "fold-postmix"),
        )
    if dtype is not None:
        model_state_dict = {
            key: state.to(dtype=dtype.as_pt()) for key, state in model_state_dict.items()
        }

    hf_state_dict: dict[str, torch.Tensor] = convert_state_to_hf(hf_config, model_state_dict)

    # model.save_pretrained fails says `tensor.reshape()` should be used instead of `tensor.view()`
    # if we do not make the state contiguous. Unfortunately this is bad for perf.
    hf_state_dict = {key: state.contiguous() for key, state in hf_state_dict.items()}

    with init_empty_weights():
        log.info("Initializing HF model with empty weights...")
        hf_model = AutoModelForCausalLM.from_config(hf_config)
        del hf_config

    hf_model.load_state_dict(hf_state_dict, assign=True)

    hf_model.config.vocab_size = vocab_size or model.vocab_size
    hf_model.resize_token_embeddings(hf_model.config.vocab_size)
    hf_model.generation_config.do_sample = True

    # The generation config inherits nothing from ``config.json`` here, since that file is fixed
    # up with tokenizer ids after this function returns. Take the ids from the tokenizer itself
    # so that the two files agree.
    if huggingface_tokenizer is not None:
        if huggingface_tokenizer.eos_token_id is None:
            log.warning("Tokenizer has no EOS token, so generation will not stop on EOS.")
        hf_model.generation_config.eos_token_id = huggingface_tokenizer.eos_token_id
        hf_model.generation_config.pad_token_id = huggingface_tokenizer.pad_token_id

    if get_fs_local_rank(process_group) == 0:
        if is_url(save_dir):
            assert work_dir is not None
            hf_model.save_pretrained(work_dir)

            copy_dir(work_dir, save_dir, save_overwrite=save_overwrite)
        else:
            target = Path(save_dir)
            if target.is_dir() and not save_overwrite:
                raise FileExistsError(target)
            target.parent.mkdir(exist_ok=True, parents=True)
            hf_model.save_pretrained(target)


@beta_feature
def save_hf_hybrid_model(
    save_dir: PathOrStr,
    model_state_dict: dict[str, Any],
    model: Transformer,
    *,
    dtype: DType | None = None,
    vocab_size: int | None = None,
    max_sequence_length: int = 65536,
) -> None:
    """
    Save a hybrid (GDN + attention) model as ``config.json`` + ``model.safetensors``.

    Unlike :func:`save_hf_model`, this writes files directly to avoid a hard dependency
    on a specific ``transformers`` version.

    :param save_dir: Directory in which to save the model.
    :param model_state_dict: The OLMo-core model state dict.
    :param model: The OLMo-core hybrid transformer model.
    :param dtype: Optional dtype to cast weights to.
    :param vocab_size: If set, truncate embeddings/lm_head to this size.
    :param max_sequence_length: Maximum sequence length for ``max_position_embeddings``.
    """
    import json

    from safetensors.torch import save_file

    if any(isinstance(module, VirtualHeadAttention) for module in model.modules()):
        raise NotImplementedError("VHA export is not supported for hybrid models")
    if getattr(model, "ple_embeddings", None) is not None:
        raise NotImplementedError("HF export does not support per-layer embeddings")
    if any(
        getattr(getattr(block, "feed_forward", None), "film", None) is not None
        for block in model.blocks.values()
    ):
        raise NotImplementedError("FiLM export is not supported for hybrid models")

    layer_types = get_hybrid_layer_types(model)
    hf_config = get_hybrid_hf_config(model, layer_types, max_seq_len=max_sequence_length)

    model_state_dict = {key: get_full_tensor(state) for key, state in model_state_dict.items()}
    hf_state = convert_hybrid_state_to_hf(model_state_dict, layer_types)

    if dtype is not None:
        hf_state = {
            k: v.to(dtype.as_pt()) if torch.is_tensor(v) else v for k, v in hf_state.items()
        }

    if vocab_size is not None:
        hf_config["vocab_size"] = vocab_size
        if "model.embed_tokens.weight" in hf_state:
            hf_state["model.embed_tokens.weight"] = hf_state["model.embed_tokens.weight"][
                :vocab_size
            ]
        if "lm_head.weight" in hf_state:
            hf_state["lm_head.weight"] = hf_state["lm_head.weight"][:vocab_size]

    log.info("Converted state dict has %d keys", len(hf_state))

    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    config_path = save_path / "config.json"
    with config_path.open("w") as f:
        json.dump(hf_config, f, indent=2)
    log.info("Saved config to %s", config_path)

    save_file(hf_state, save_path / "model.safetensors")
    log.info("Saved weights to %s", save_path / "model.safetensors")
