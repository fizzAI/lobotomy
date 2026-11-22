"""Shared Hugging Face conversion forward validation and debug capture."""

import logging
import re
from functools import partial
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM

from lobotomy.modeling.nn.conversion.state_mapping import StateType, TemplatePlaceholder
from lobotomy.modeling.nn.transformer.model import Transformer
from lobotomy.runtime.dtypes import DType

from .convert import get_converter_from_hf, get_converter_to_hf

log = logging.getLogger(__name__)


def _register_debug_hooks(hf_model: torch.nn.Module, model: Transformer):
    MAX_DIM_SIZE = 1_000_000

    olmo_core_debug_state: dict[str, tuple[int, torch.Tensor]] = {}
    hf_debug_state: dict[str, tuple[int, torch.Tensor]] = {}

    def module_hook(
        debug_state: dict[str, tuple[int, torch.Tensor]],
        model_type: str,
        name: str,
        _: torch.nn.Module,
        args,
        output,
    ):
        if (
            model_type == "hf"
            and re.match(r"model.layers.\d+.mlp$", name)
            and isinstance(output, tuple)
        ):
            # Special casing for FlexOlmo moe
            assert isinstance(output[0], torch.Tensor), (name, output)
            output = output[0]
        if (
            model_type == "hf"
            and re.match(r"model.layers.\d+.block_sparse_moe$", name)
            and isinstance(output, tuple)
        ):
            # Special casing for HF moe
            assert isinstance(output[0], torch.Tensor), (name, output)
            output = output[0]
        if model_type == "hf" and re.match(r"model.layers.\d+.mlp.gate$", name):
            # Special casing for FlexOlmo router
            assert isinstance(output, torch.Tensor), (name, output)
            router_logits = output.detach().clone()
            routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
            # Like topk, but we keep all the data. This will hopefully go ok.
            routing_weights, routing_indices = torch.sort(routing_weights, descending=True, dim=-1)
            output = routing_weights
            module_hook(debug_state, model_type, f"{name}.indices", _, args, routing_indices)
        if model_type == "hf" and re.match(r"model.layers.\d+.block_sparse_moe.gate$", name):
            # Special casing for HF moe router
            assert isinstance(output, torch.Tensor), (name, output)
            router_logits = output.detach().clone()
            routing_weights = F.sigmoid(router_logits.float())
            # Like topk, but we keep all the data. This will hopefully go ok.
            routing_weights, routing_indices = torch.sort(routing_weights, descending=True, dim=-1)
            output = routing_weights
            module_hook(debug_state, model_type, f"{name}.indices", _, args, routing_indices)
        if model_type == "lobotomy.modeling" and re.match(
            r"blocks.\d+.feed_forward_moe.router$", name
        ):
            # Special casing for OLMo Core moe router
            assert isinstance(output, tuple), (name, output)
            assert len(output) >= 2, (name, output)
            assert isinstance(output[1], torch.Tensor), (name, output[1])
            module_hook(debug_state, model_type, f"{name}.indices", _, args, output[1])

            assert isinstance(output[0], torch.Tensor), (name, output[0])
            output = output[0]

        if len(args) >= 1 and isinstance(args[0], torch.Tensor):
            state_name = f"{name}|input"
            input = args[0].detach()
            for i, size in enumerate(input.shape):
                input = input.narrow(i, 0, min(size, MAX_DIM_SIZE))
            debug_state[state_name] = (len(debug_state), input)
        if isinstance(output, torch.Tensor):
            state_name = f"{name}|output"
            output = output.detach()
            for i, size in enumerate(output.shape):
                output = output.narrow(i, 0, min(size, MAX_DIM_SIZE))
            debug_state[state_name] = (len(debug_state), output)

    handles = []
    for name, module in model.named_modules():
        handles.append(
            module.register_forward_hook(
                partial(module_hook, olmo_core_debug_state, "lobotomy.modeling", name)
            )
        )
    for name, module in hf_model.named_modules():
        handles.append(
            module.register_forward_hook(partial(module_hook, hf_debug_state, "hf", name))
        )

    return olmo_core_debug_state, hf_debug_state, handles


def run_validation_forwards(
    hf_path: str | Path,
    model: Transformer,
    vocab_size: int,
    *,
    debug: bool = False,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
    sliding_window: int | None = None,
    hf_revision: str | None = None,
    trust_remote_code: bool = False,
    reference_fp32: bool = False,
):
    """Run HF and core forwards, returning config, logits, and directional debug states.

    Revision and remote-code policy are explicit so import and export retain their
    respective loading behavior. Debug hooks are removed even when a forward fails.
    """
    device = device or torch.device("cpu")
    input_ids = torch.randint(0, vocab_size, (1, 60), device=device)
    kwargs: dict[str, Any] = {}
    if hf_revision is not None:
        kwargs["revision"] = hf_revision
    is_sliding = any(
        getattr(block.attention, "window_size", (-1, -1)) != (-1, -1)
        for block in model.blocks.values()
    )
    config_kwargs = dict(kwargs)
    if is_sliding and sliding_window is not None:
        config_kwargs["sliding_window"] = sliding_window
    hf_config = AutoConfig.from_pretrained(
        hf_path,
        trust_remote_code=trust_remote_code,
        **config_kwargs,
    )
    if reference_fp32 and getattr(hf_config, "gated_residual", None) is not None:
        hf_config.residual_dtype = None
    hf_model = (
        AutoModelForCausalLM.from_pretrained(
            hf_path,
            torch_dtype="auto",
            config=hf_config,
            trust_remote_code=trust_remote_code
            and "AutoModelForCausalLM" in (getattr(hf_config, "auto_map", None) or {}),
            attn_implementation="sdpa",
            **kwargs,
        )
        .to(device)
        .eval()
    )
    hf_config = hf_model.config
    if reference_fp32:
        hf_model.float()
    olmo_core_state, hf_state, handles = {}, {}, []
    residual_dtype = model.residual_dtype
    if debug:
        olmo_core_state, hf_state, handles = _register_debug_hooks(hf_model, model)
    try:
        with torch.no_grad():
            hf_logits = hf_model(input_ids=input_ids).logits
        del hf_model
        if is_sliding and sliding_window is not None:
            for block in model.blocks.values():
                if getattr(block.attention, "window_size", (-1, -1)) != (-1, -1):
                    block.attention.window_size = (sliding_window - 1, 0)
        if dtype is not None:
            model = model.to(dtype=dtype)
        elif not trust_remote_code:
            model = model.to(dtype=getattr(hf_config, "torch_dtype", torch.float32))
        if reference_fp32:
            model = model.float()
            model.residual_dtype = None
        model = model.to(device=device).eval()
        with torch.no_grad():
            logits = model(input_ids=input_ids)
    finally:
        model.residual_dtype = residual_dtype
        for handle in handles:
            handle.remove()
    return hf_config, hf_logits, logits, olmo_core_state, hf_state


def validate_conversion(
    hf_path: str | Path,
    model: Transformer,
    vocab_size: int,
    *,
    from_hf: bool = False,
    hf_revision: str = "main",
    debug: bool = False,
    dtype: DType | None = None,
    device: torch.device | None = None,
    sliding_window: int | None = None,
):
    """Check that a Hugging Face checkpoint and the reference model agree.

    ``from_hf=False`` validates a checkpoint exported from ``model``. ``from_hf=True``
    validates a checkpoint that ``model`` was imported from. Both directions compare the
    forward logits and, in debug mode, the per-module state that the converter maps.
    """
    if from_hf:
        hf_config, hf_logits, logits, olmo_core_state, hf_state = run_validation_forwards(
            hf_path,
            model,
            vocab_size,
            debug=debug,
            device=device,
            sliding_window=sliding_window,
            hf_revision=hf_revision,
        )
        state_converter = get_converter_from_hf(getattr(hf_config, "model_type", None))
        source_state, destination_state = hf_state, olmo_core_state
        source_label, destination_label = "HF", "OLMo Core"
    else:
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
        state_converter = get_converter_to_hf(getattr(hf_config, "model_type", None))
        source_state, destination_state = olmo_core_state, hf_state
        source_label, destination_label = "OLMo Core", "HF"

    if debug:
        _compare_debug_states(
            source_state,
            destination_state,
            state_converter,
            hf_config=hf_config,
            source_label=source_label,
            destination_label=destination_label,
        )

    torch.testing.assert_close(
        hf_logits[..., :vocab_size].float(), logits[..., :vocab_size].float(), rtol=1e-4, atol=1e-4
    )


def _compare_debug_states(
    source_state: dict[str, tuple[int, torch.Tensor]],
    destination_state: dict[str, tuple[int, torch.Tensor]],
    state_converter,
    *,
    hf_config,
    source_label: str,
    destination_label: str,
) -> None:
    if not hasattr(hf_config, "num_hidden_layers"):
        raise ValueError(f"Number of hidden layers missing in HF config: {hf_config}")
    n_layers: int = hf_config.num_hidden_layers
    if hf_config.model_type == "rambley_v2":
        n_layers = max(n_layers, len(hf_config.mtp_configs))
    n_experts: int | None = getattr(hf_config, "num_experts", None)

    placeholder_bounds = {TemplatePlaceholder.LAYER: n_layers}
    if n_experts:
        placeholder_bounds[TemplatePlaceholder.EXPERT] = n_experts

    source_empty_state = {key.split("|")[0]: None for key in source_state}
    state_mapping = state_converter.get_mappings(
        source_empty_state, placeholder_bounds, state_type=StateType.module
    )
    del source_empty_state

    simple_module_name_mapping = {
        mapping.source_keys[0]: mapping.dest_keys
        for mapping in state_mapping
        if len(mapping.source_keys) == 1
    }

    log.info(f"simple mapping: {simple_module_name_mapping}")
    log.info(f"{destination_label} state keys: {destination_state.keys()}")
    log.info(f"{source_label} state keys: {source_state.keys()}")

    for source_state_name, (_, source_tensor) in sorted(
        source_state.items(), key=lambda item: item[1][0]
    ):
        source_key, state_type = source_state_name.split("|")
        if source_key not in simple_module_name_mapping:
            log.warning(
                f"No 1-to-many param mapping found for module {source_key}, "
                f"cannot compare to {destination_label}"
            )
            continue

        destination_names = simple_module_name_mapping[source_key]
        for i_key, destination_name in enumerate(destination_names):
            destination_state_name = f"{destination_name}|{state_type}"
            if destination_state_name not in destination_state:
                log.warning(
                    f"No {destination_label} state found for param {destination_state_name}, "
                    f"cannot compare to {source_label}"
                )
                continue

            _, destination_tensor = destination_state[destination_state_name]
            if destination_tensor.shape[0] < len(destination_names):
                log.warning(
                    f"Unable to chunk {destination_label} state {destination_state_name} "
                    f"into {len(destination_names)} pieces"
                )
                continue
            destination_tensor = destination_tensor.tensor_split(len(destination_names), dim=0)[
                i_key
            ]

            if source_tensor.shape != destination_tensor.shape:
                log.info(
                    f"{source_state_name}, {destination_state_name} shape mismatch: "
                    f"{source_tensor.shape} {destination_tensor.shape}"
                )
            if source_tensor.dtype != destination_tensor.dtype:
                log.info(
                    f"{source_state_name}, {destination_state_name} dtype mismatch: "
                    f"{source_tensor.dtype} {destination_tensor.dtype}"
                )
            if len(source_tensor.squeeze().shape) == len(destination_tensor.squeeze().shape):
                source_tensor = source_tensor.squeeze()
                destination_tensor = destination_tensor.squeeze()

                common_shape = tuple(
                    min(source_dim, destination_dim)
                    for source_dim, destination_dim in zip(
                        source_tensor.shape, destination_tensor.shape, strict=False
                    )
                )
                for i, dim in enumerate(common_shape):
                    source_tensor = source_tensor.narrow(i, 0, dim)
                    destination_tensor = destination_tensor.narrow(i, 0, dim)
                if not torch.is_floating_point(source_tensor) or not torch.is_floating_point(
                    destination_tensor
                ):
                    diff_elements = source_tensor != destination_tensor
                    log.info(
                        f"{source_state_name}, {destination_state_name} different elements: "
                        f"{diff_elements.sum()} / {diff_elements.numel()}"
                    )
                log.info(
                    f"{source_state_name}, {destination_state_name} element diff abs mean: "
                    f"{(source_tensor - destination_tensor).float().abs().mean()}"
                )
