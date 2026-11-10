"""Shared Hugging Face conversion forward validation and debug capture."""

import logging
import re
from functools import partial
from pathlib import Path
from typing import Any, Dict, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM

from lobotomy.modeling.nn.transformer.model import Transformer

log = logging.getLogger(__name__)


def _register_debug_hooks(hf_model: torch.nn.Module, model: Transformer):
    MAX_DIM_SIZE = 1_000_000

    olmo_core_debug_state: Dict[str, Tuple[int, torch.Tensor]] = {}
    hf_debug_state: Dict[str, Tuple[int, torch.Tensor]] = {}

    def module_hook(
        debug_state: Dict[str, Tuple[int, torch.Tensor]],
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
        if model_type == "lobotomy.modeling" and re.match(r"blocks.\d+.feed_forward_moe.router$", name):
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
    kwargs: Dict[str, Any] = {}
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
