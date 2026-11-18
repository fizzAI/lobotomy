"""
Utilities for converting OLMo Core checkpoints to HuggingFace format.

This module exposes :func:`convert_checkpoint_to_hf`, :func:`validate_conversion`, and
:func:`load_config` for both programmatic use (e.g. from a training callback) and from
the ``lobotomy-export-hf`` command (``lobotomy.hf.export_to_hf``).

Supports both standard architectures (olmo2, olmo3) and hybrid (GDN + attention)
architectures. Hybrid models are saved as raw ``config.json`` + ``model.safetensors``
rather than using ``save_pretrained()``.
"""

import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, Optional

import rich
import torch
import torch.distributed.checkpoint.state_dict as dist_cp_sd
from transformers import AutoConfig, AutoTokenizer

from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.io.aliases import PathOrStr
from lobotomy.runtime.dtypes import DType
from lobotomy.modeling.tokenizer import TokenizerConfig
from lobotomy.modeling.distributed.checkpoint import load_model_and_optim_state
from lobotomy.io import download, file_exists, join_path
from lobotomy.modeling.nn.attention import AttentionBackendName, AttentionConfig, AttentionType
from lobotomy.modeling.nn.conversion.state_mapping import StateType, TemplatePlaceholder
from lobotomy.modeling.nn.moe.moe import MoEType
from lobotomy.modeling.nn.transformer.config import TransformerBlockConfig, TransformerConfig
from lobotomy.modeling.nn.transformer.model import Transformer

from .checkpoint import save_hf_hybrid_model, save_hf_model
from .config import is_olmo_hybrid_model
from .convert import get_converter_to_hf
from .validation import run_validation_forwards

log = logging.getLogger(__name__)


def convert_checkpoint_to_hf(
    original_checkpoint_path: str | Path | None,
    output_path: str | Path,
    transformer_config_dict: Dict[str, Any],
    tokenizer_config_dict: Dict[str, Any],
    *,
    model_state_dict: Optional[Dict[str, Any]] = None,
    dtype: Optional[DType] = None,
    tokenizer_id: str | None = None,
    max_sequence_length: int | None = None,
    validate: bool = True,
    debug: bool = False,
    device: torch.device | None = None,
    moe_capacity_factor: float | None = None,
    validation_device: torch.device | None = None,
    validation_sliding_window: int | None = None,
    vha_export: str = "unfolded",
) -> None:
    """
    Convert an OLMo Core checkpoint to HuggingFace format.

    :param original_checkpoint_path: Path to the original checkpoint. Can be ``None`` if
        ``model_state_dict`` is provided.
    :param output_path: Where to save the converted model.
    :param transformer_config_dict: Dictionary form of OLMo Core model config.
    :param tokenizer_config_dict: Dictionary form of OLMo Core tokenizer config.
    :param model_state_dict: Optional pre-gathered model state dict. If provided, weights are
        taken from this instead of loading from ``original_checkpoint_path``.
    """
    if model_state_dict is None and original_checkpoint_path is None:
        raise ValueError("Either model_state_dict or original_checkpoint_path must be provided")
    if max_sequence_length is not None and max_sequence_length <= 0:
        raise ValueError(f"Invalid sequence length: {max_sequence_length}")
    if vha_export not in ("folded", "unfolded", "fold-premix", "fold-postmix"):
        raise ValueError("vha_export must be unfolded, folded, fold-premix, or fold-postmix")

    if "stages" in transformer_config_dict:
        try:
            from lobotomy.experiments.nn.hnet.export import convert_hnet_checkpoint
        except ImportError as exc:
            raise OLMoConfigurationError(
                "This checkpoint contains an H-Net model. Install and import the "
                "`experiments` package (lobotomy.experiments) to convert it."
            ) from exc

        return convert_hnet_checkpoint(
            original_checkpoint_path,
            output_path,
            transformer_config_dict,
            tokenizer_config_dict,
            model_state_dict=model_state_dict,
            dtype=dtype,
            max_sequence_length=max_sequence_length,
            validate=validate,
        )
    model_config = TransformerConfig.from_dict(transformer_config_dict)
    # Residual precision is a training execution policy, not a weight property.
    # Only GR exports implement this override; validation runs without autocast.
    # Build the export-only reference using the selected export/weight dtype.
    if model_config.residual_dtype is not None and model_config.hyper_connection is None:
        log.info("Disabling training residual_dtype override for HF conversion and validation")
        model_config.residual_dtype = None
    rich.print(model_config)

    validation_device = validation_device or torch.device("cpu")

    if isinstance(model_config.block, dict):
        block_entries: list[tuple[str, TransformerBlockConfig]] = [
            (f"block type '{name}'", block_config)
            for name, block_config in model_config.block.items()
        ]
    else:
        assert isinstance(model_config.block, TransformerBlockConfig)
        block_entries = [("base block", model_config.block)]
    if model_config.block_overrides:
        block_entries.extend(
            (f"block override {idx}", block_config)
            for idx, block_config in sorted(model_config.block_overrides.items())
        )
    if model_config.mtp is not None and model_config.mtp.block is not None:
        block_entries.append(("MTP block", model_config.mtp.block))

    def prepare_block_for_conversion(
        block_label: str, block_config: TransformerBlockConfig
    ) -> None:
        nonlocal device, validation_device
        attention_config = block_config.sequence_mixer
        if not isinstance(attention_config, AttentionConfig):
            log.info(
                f"Block {block_label} uses non-attention sequence mixer ({type(attention_config).__name__}), "
                f"skipping attention backend override"
            )
            return
        if attention_config.dynamic_conv is not None:
            raise NotImplementedError(
                f"HF export does not yet support dynamic convolution in {block_label}"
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
                    f"Fused attention requires flash attention for {block_label}, using GPU and {backend} backend for conversion and validation"
                )
                device = torch.device("cuda")
                validation_device = torch.device("cuda")
                attention_config.backend = backend
            except RuntimeError as e:
                raise RuntimeError(
                    f"Fused attention requires a flash attention backend for {block_label}, but {backend} is not supported"
                ) from e

        elif validate and attention_config.backend != AttentionBackendName.torch:
            backend_name = attention_config.backend.name if attention_config.backend else "None"
            log.info(
                f"Overriding attention backend from {backend_name} to torch for {block_label} conversion and validation to make validation less likely to fail."
            )
            attention_config.backend = AttentionBackendName.torch

        if moe_capacity_factor is not None and block_config.feed_forward_moe is not None:
            block_config.feed_forward_moe.capacity_factor = moe_capacity_factor

    for block_label, block_config in block_entries:
        prepare_block_for_conversion(block_label, block_config)

    model = model_config.build(init_device="meta")
    model.to_empty(device=device or torch.device("cpu"))

    tokenizer_config = TokenizerConfig.from_dict(tokenizer_config_dict)
    vocab_size = tokenizer_config.vocab_size

    tokenizer_path = (
        Path(original_checkpoint_path).parent / "tokenizer"
        if original_checkpoint_path is not None
        else None
    )
    huggingface_tokenizer = None
    if tokenizer_config.backend == "bytes":
        try:
            from lobotomy.experiments.nn.hnet.export import save_byte_tokenizer
        except ImportError as exc:
            raise OLMoConfigurationError(
                "Byte tokenizers require the `experiments` package (lobotomy.experiments)."
            ) from exc

        huggingface_tokenizer = save_byte_tokenizer(
            tokenizer_config, output_path, max_sequence_length=max_sequence_length or 32768
        )
    elif tokenizer_path is not None and tokenizer_path.exists():
        log.info(f"Saving preexisting tokenizer from {tokenizer_path}")
        huggingface_tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        huggingface_tokenizer.save_pretrained(output_path)
        print(f"Successfully saved model tokenizer to '{output_path}'")
        max_sequence_length = max_sequence_length or getattr(
            huggingface_tokenizer, "model_max_length", None
        )
    else:
        tokenizer_id = tokenizer_id or tokenizer_config.identifier
        if tokenizer_id is not None:
            log.info(
                f"Saving HF tokenizer {tokenizer_id}, using updated config from tokenizer config data and script arguments"
            )
            huggingface_tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)
            max_sequence_length = max_sequence_length or getattr(
                huggingface_tokenizer, "model_max_length", None
            )
            huggingface_tokenizer.model_max_length = max_sequence_length
            huggingface_tokenizer.pad_token_id = tokenizer_config.pad_token_id
            huggingface_tokenizer.bos_token_id = tokenizer_config.bos_token_id
            huggingface_tokenizer.eos_token_id = tokenizer_config.eos_token_id
            huggingface_tokenizer.save_pretrained(output_path)
            log.info(f"Successfully saved tokenizer {tokenizer_id}")
        else:
            log.info(
                "No tokenizer passed in script arguments or in experiment config, skipping saving tokenizer"
            )

    with TemporaryDirectory() as work_dir:
        if model_state_dict is None:
            assert original_checkpoint_path is not None
            model_and_optim_dir = (
                original_checkpoint_path
                if str(original_checkpoint_path).rstrip("/").endswith("/model_and_optim")
                else join_path(original_checkpoint_path, "model_and_optim")
            )
            log.info(f"Loading checkpoint from '{model_and_optim_dir}'")
            load_model_and_optim_state(
                model_and_optim_dir,
                model,
                work_dir=work_dir,
            )
            log.info(f"Saving checkpoint to '{output_path}'")
            state_dict_options = dist_cp_sd.StateDictOptions(
                flatten_optimizer_state_dict=True, cpu_offload=True
            )
            model_state_dict = dist_cp_sd.get_model_state_dict(model, options=state_dict_options)
        else:
            log.info(f"Using provided model state dict, saving to '{output_path}'")
            # Load the provided state dict into the model so that validation works.
            model.load_state_dict(model_state_dict)

        if model.tie_word_embeddings and model.embeddings is not None and model.lm_head is not None:
            embedding_weight = model_state_dict["embeddings.weight"]
            output_weight = model_state_dict["lm_head.w_out.weight"]
            if not torch.equal(embedding_weight, output_weight):
                log.warning("Checkpoint has different input and output weights despite tie_word_embeddings=true; preserving both as untied weights")
                model.tie_word_embeddings = False

        hybrid = is_olmo_hybrid_model(model)

        if hybrid:
            if any(
                isinstance(block_config.sequence_mixer, AttentionConfig)
                and block_config.sequence_mixer.name == AttentionType.virtual
                for _, block_config in block_entries
            ):
                raise NotImplementedError("VHA export is not supported for hybrid models")
            log.info("Detected hybrid model (GDN + attention layers)")
            save_hf_hybrid_model(
                output_path,
                model_state_dict,
                model,
                dtype=dtype,
                vocab_size=vocab_size,
                max_sequence_length=max_sequence_length or 65536,
            )
        else:
            if (
                isinstance(model_config.block, TransformerBlockConfig)
                and (moe_config := model_config.block.feed_forward_moe) is not None
            ):
                if moe_config.name == MoEType.dropless:
                    for k, v in model_state_dict.items():
                        # We need to reshape the w1 and w3 weights for the dropless MoE because conversion
                        # can't distinguish between dropless and regular MoE, and dropless MoE
                        # weights are shaped differently to regular MoE.
                        if k.endswith(".feed_forward_moe.experts.mlp.w1") or k.endswith(
                            ".feed_forward_moe.experts.mlp.w3"
                        ):
                            assert isinstance(v, torch.Tensor), (k, v)
                            model_state_dict[k] = (
                                v.reshape(moe_config.num_experts, moe_config.hidden_size, -1)
                                .permute(0, 2, 1)
                                .reshape(-1, moe_config.hidden_size)
                            )
                            log.info(f"Reshaped {k} because MoE is dropless")
                elif moe_config.name == MoEType.default:
                    log.warning(
                        f"MoE is {moe_config.name}, which may drop activations and cause validation to fail. You can try mitigating this by setting '--moe-capacity-factor' to a higher value."
                    )

            save_hf_model(
                output_path,
                model_state_dict,
                model,
                huggingface_tokenizer=huggingface_tokenizer,
                dtype=dtype,
                vocab_size=vocab_size,
                work_dir=work_dir,
                save_overwrite=True,
                vha_export=vha_export,
            )

        log.info(f"Successfully saved converted model to '{output_path}'")

    # Fix up config.json with tokenizer info and max_position_embeddings.
    log.info(
        "Fixing HF config using updated config from tokenizer config data and script arguments"
    )
    huggingface_config = AutoConfig.from_pretrained(output_path, trust_remote_code=True)
    if max_sequence_length is not None:
        huggingface_config.max_position_embeddings = max_sequence_length
    huggingface_config.pad_token_id = tokenizer_config.pad_token_id
    huggingface_config.bos_token_id = tokenizer_config.bos_token_id
    huggingface_config.eos_token_id = tokenizer_config.eos_token_id
    huggingface_config.save_pretrained(output_path)
    log.info(
        "Successfully fixed config using updated config from tokenizer config data and script arguments"
    )

    if validate:
        log.info("Validating converted model")
        validate_conversion(
            output_path,
            model,
            tokenizer_config.vocab_size,
            debug=debug,
            dtype=dtype,
            device=validation_device,
            sliding_window=validation_sliding_window,
        )
        log.info("Validation completed successful")


def validate_conversion(
    hf_path: str | Path,
    model: Transformer,
    vocab_size: int,
    debug: bool = False,
    dtype: DType | None = None,
    device: torch.device | None = None,
    sliding_window: int | None = None,
):
    hf_config, hf_logits, logits, olmo_core_state, hf_state = run_validation_forwards(
        hf_path,
        model,
        vocab_size,
        debug=debug,
        dtype=dtype.as_pt() if dtype is not None else None,
        device=device,
        sliding_window=sliding_window,
        trust_remote_code=True,
        reference_fp32=True,
    )

    if debug:
        state_converter = get_converter_to_hf(getattr(hf_config, "model_type", None))
        if not hasattr(hf_config, "num_hidden_layers"):
            raise ValueError(f"Number of hidden layers missing in HF config: {hf_config}")
        n_layers: int = hf_config.num_hidden_layers
        if hf_config.model_type == "rambley_v2":
            n_layers = max(n_layers, len(hf_config.mtp_configs))
        n_experts: int | None = getattr(hf_config, "num_experts", None)

        placeholder_bounds = {
            TemplatePlaceholder.LAYER: n_layers,
        }
        if n_experts:
            placeholder_bounds[TemplatePlaceholder.EXPERT] = n_experts

        olmo_debug_empty_state = {key.split("|")[0]: None for key in olmo_core_state.keys()}
        state_mapping = state_converter.get_mappings(
            olmo_debug_empty_state, placeholder_bounds, state_type=StateType.module
        )
        del olmo_debug_empty_state

        simple_module_name_mapping = {
            mapping.source_keys[0]: mapping.dest_keys
            for mapping in state_mapping
            if len(mapping.source_keys) == 1
        }

        log.info(f"simple mapping: {simple_module_name_mapping}")
        log.info(f"hf_state keys: {hf_state.keys()}")
        log.info(f"olmo_core_state keys: {olmo_core_state.keys()}")

        for olmo_core_state_name, (_, olmo_core_tensor) in sorted(
            olmo_core_state.items(), key=lambda item: item[1][0]
        ):
            olmo_core_key, state_type = olmo_core_state_name.split("|")
            if olmo_core_key in simple_module_name_mapping:
                olmo_core_module_name = olmo_core_key
            else:
                log.warning(
                    f"No 1-to-many param mapping found for module {olmo_core_key}, cannot compare to HF"
                )
                continue

            hf_param_names = simple_module_name_mapping[olmo_core_module_name]
            for i_key, hf_param_name in enumerate(hf_param_names):
                hf_state_name = f"{hf_param_name}|{state_type}"
                if f"{hf_param_name}|{state_type}" in hf_state:
                    hf_state_name = f"{hf_param_name}|{state_type}"
                else:
                    log.warning(
                        f"No HF state found for param {hf_state_name}, cannot compare to OLMo Core"
                    )
                    continue

                _, hf_tensor = hf_state[hf_state_name]
                if hf_tensor.shape[0] < len(hf_param_names):
                    log.warning(
                        f"Unable to chunk HF state {hf_state_name} into {len(hf_param_names)} pieces"
                    )
                    continue
                hf_tensor = hf_tensor.tensor_split(len(hf_param_names), dim=0)[i_key]

                if olmo_core_tensor.shape != hf_tensor.shape:
                    log.info(
                        f"{olmo_core_state_name}, {hf_state_name} shape mismatch: {olmo_core_tensor.shape} {hf_tensor.shape}"
                    )
                if olmo_core_tensor.dtype != hf_tensor.dtype:
                    log.info(
                        f"{olmo_core_state_name}, {hf_state_name} dtype mismatch: {olmo_core_tensor.dtype} {hf_tensor.dtype}"
                    )
                if len(olmo_core_tensor.squeeze().shape) == len(hf_tensor.squeeze().shape):
                    olmo_core_tensor = olmo_core_tensor.squeeze()
                    hf_tensor = hf_tensor.squeeze()

                    common_shape = tuple(
                        min(olmo_core_dim, hf_dim)
                        for olmo_core_dim, hf_dim in zip(olmo_core_tensor.shape, hf_tensor.shape)
                    )
                    for i, dim in enumerate(common_shape):
                        olmo_core_tensor = olmo_core_tensor.narrow(i, 0, dim)
                        hf_tensor = hf_tensor.narrow(i, 0, dim)
                    if not torch.is_floating_point(olmo_core_tensor) or not torch.is_floating_point(
                        hf_tensor
                    ):
                        diff_elements = olmo_core_tensor != hf_tensor
                        log.info(
                            f"{olmo_core_state_name}, {hf_state_name} different elements: {diff_elements.sum()} / {diff_elements.numel()}"
                        )
                    log.info(
                        f"{olmo_core_state_name}, {hf_state_name} element diff abs mean: {(olmo_core_tensor - hf_tensor).float().abs().mean()}"
                    )

    torch.testing.assert_close(
        hf_logits[..., :vocab_size].float(), logits[..., :vocab_size].float(), rtol=1e-4, atol=1e-4
    )


def load_config(checkpoint_input_dir: PathOrStr) -> dict:
    """
    Load the experiment config from an OLMo Core checkpoint directory.

    :raises RuntimeError: If the config is missing or does not contain a model configuration.
    """
    if not file_exists(f"{checkpoint_input_dir}/config.json"):
        raise RuntimeError(f"Config file not found at {checkpoint_input_dir}")

    with download(f"{checkpoint_input_dir}/config.json").open("r", encoding="utf-8") as f:
        config_dict = json.load(f)

    if "model" not in config_dict:
        raise RuntimeError(
            f"Config file at {checkpoint_input_dir} is not an OLMo core experiment config, ignoring"
        )

    return config_dict
