"""Benchmark AttnRes or patch loss forward/backward with synthetic data on one CUDA device.

Run the same command in the original and modified checkouts. Compilation and
warmup are excluded; each result includes all repetition timings to expose GPU
contention. Model measurements include the language-model loss, but no optimizer,
data loader, or distributed communication. Defaults approximate the Fizz 10m
shape with PyTorch SDPA, BF16 autocast, and BF16 residuals.

Examples::

    uv run python -m lobotomy.experiments.scripts.benchmark_attention_residual --block-size 4
    uv run python -m lobotomy.experiments.scripts.benchmark_attention_residual --block-size 0
    uv run python -m lobotomy.experiments.scripts.benchmark_attention_residual --kind mixer --depth 8
    uv run python -m lobotomy.experiments.scripts.benchmark_attention_residual --kind patch_loss --loss-implementation fused_linear
"""

import argparse
import hashlib
import inspect
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Callable

import torch

from lobotomy.runtime.dtypes import DType
from lobotomy.modeling.nn.attention import AttentionBackendName
from lobotomy.modeling.nn.attention_residual import AttentionResidual, AttentionResidualConfig
from lobotomy.modeling.nn.layer_norm import RMSNorm
from lobotomy.modeling.nn.lm_head import LMHeadConfig, LMLossImplementation
from lobotomy.modeling.nn.transformer import (
    TransformerActivationCheckpointingMode,
    TransformerBlockType,
    TransformerConfig,
)


def positive_int(value: str) -> int:
    """Parse a positive benchmark dimension or iteration count."""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def make_step(args: argparse.Namespace) -> tuple[Callable[[], None], int]:
    """Return a reproducible forward/backward step and its parameter count."""
    dtype = getattr(torch, args.residual_dtype)
    if args.kind == "patch_loss":
        module = LMHeadConfig(
            bias=False, loss_implementation=LMLossImplementation(args.loss_implementation)
        ).build(d_model=args.width, vocab_size=args.vocab_size, init_device="cuda")
        values = torch.randn(
            args.batch_size,
            args.sequence_length,
            args.width,
            device="cuda",
            dtype=dtype,
            requires_grad=True,
        )
        labels = torch.randint(
            args.vocab_size, (args.batch_size, args.sequence_length, args.patch_size), device="cuda"
        )
        if not args.eager:
            module.compile(fullgraph=False, mode=args.compile_mode)

        def patch_step():
            module.zero_grad(set_to_none=True)
            values.grad = None
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = module(values, labels=labels, z_loss_multiplier=1e-5)
            output.loss.backward()

        return patch_step, sum(p.numel() for p in module.parameters())

    if args.kind == "mixer":
        # Keep default calls compatible with older checkouts used as baselines.
        module = (
            AttentionResidual(args.width)
            if args.backend == "torch"
            else AttentionResidual(
                args.width,
                backend=args.backend,
                fla_checkpoint_level=args.fla_checkpoint_level,
                fla_fuse_norm=args.fla_fuse_norm,
                fla_reuse_rms=args.fla_reuse_rms,
            )
        ).cuda()
        norm = RMSNorm(size=args.width, eps=1e-6, bias=False).cuda() if args.output_norm else None
        values = torch.randn(
            args.depth,
            args.batch_size,
            args.sequence_length,
            args.width,
            device="cuda",
            dtype=dtype,
            requires_grad=True,
        )
        grad = torch.randn_like(values[0])
        with torch.no_grad():
            module.query.normal_(std=0.1)
        if not args.eager:
            module.compile(fullgraph=True, mode=args.compile_mode)

        def mixer_step():
            module.zero_grad(set_to_none=True)
            values.grad = None
            if norm is not None:
                norm.zero_grad(set_to_none=True)
            output = module(values) if norm is None else module(values, norm=norm)
            output.backward(grad)

        return mixer_step, sum(p.numel() for p in module.parameters()) + (
            sum(p.numel() for p in norm.parameters()) if norm is not None else 0
        )

    config = TransformerConfig.llama_like(
        d_model=args.width,
        vocab_size=args.vocab_size,
        n_layers=args.layers,
        n_heads=args.heads,
        n_kv_heads=args.kv_heads,
        hidden_size_multiplier=2.5,
        qk_norm=True,
        layer_norm_eps=1e-6,
        attn_backend=AttentionBackendName.torch,
        block_name=TransformerBlockType(args.block_name),
        tie_word_embeddings=True,
        residual_dtype=DType(args.residual_dtype),
        attention_residual=(
            (
                AttentionResidualConfig(block_size=args.block_size)
                if args.backend == "torch"
                else AttentionResidualConfig(
                    block_size=args.block_size,
                    backend=args.backend,
                    fla_checkpoint_level=args.fla_checkpoint_level,
                    fla_fuse_norm=args.fla_fuse_norm,
                    fla_reuse_rms=args.fla_reuse_rms,
                )
            )
            if args.block_size
            else None
        ),
    )
    model = config.build(init_device="meta")
    model.init_weights(device=torch.device("cuda"), max_seq_len=args.sequence_length)
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, AttentionResidual):
                module.query.normal_(std=0.1)
    if args.checkpoint:
        model.apply_activation_checkpointing(mode=TransformerActivationCheckpointingMode.full)
    if not args.eager:
        model.apply_compile(mode=args.compile_mode)
    inputs = torch.randint(args.vocab_size, (args.batch_size, args.sequence_length), device="cuda")

    def step():
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(inputs, labels=inputs).loss
        loss.backward()

    return step, model.num_params


def main():
    """Print JSON timing samples and peak allocated memory after warmup."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("model", "mixer", "patch_loss"), default="model")
    parser.add_argument("--patch-size", type=positive_int, default=4)
    parser.add_argument(
        "--loss-implementation", choices=("default", "fused_linear"), default="default"
    )
    parser.add_argument("--label", default="")
    parser.add_argument("--block-size", type=int, default=4, help="0 disables AttnRes")
    parser.add_argument("--backend", choices=("torch", "fla"), default="torch")
    parser.add_argument("--fla-checkpoint-level", type=int, choices=(0, 1), default=1)
    parser.add_argument("--fla-fuse-norm", action="store_true")
    parser.add_argument("--fla-reuse-rms", action="store_true", help="model-only source RMS reuse")
    parser.add_argument(
        "--output-norm", action="store_true", help="include RMSNorm in mixer timing"
    )
    parser.add_argument(
        "--block-name", choices=("default", "reordered_norm"), default="reordered_norm"
    )
    parser.add_argument("--depth", type=positive_int, default=8, help="mixer source count")
    parser.add_argument("--width", type=positive_int, default=192)
    parser.add_argument("--layers", type=positive_int, default=8)
    parser.add_argument("--heads", type=positive_int, default=6)
    parser.add_argument("--kv-heads", type=positive_int, default=2)
    parser.add_argument("--vocab-size", type=positive_int, default=16384)
    parser.add_argument("--batch-size", type=positive_int, default=8)
    parser.add_argument("--sequence-length", type=positive_int, default=512)
    parser.add_argument("--residual-dtype", choices=("float32", "bfloat16"), default="bfloat16")
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--checkpoint", action="store_true", help="full block checkpointing")
    parser.add_argument("--compile-mode", default="default")
    parser.add_argument("--warmup", type=positive_int, default=10)
    parser.add_argument("--steps", type=positive_int, default=20)
    parser.add_argument("--repeats", type=positive_int, default=5)
    parser.add_argument("--profile", help="save a Chrome trace of an extra step after timing")
    args = parser.parse_args()
    if args.block_size < 0:
        parser.error("--block-size must be nonnegative")
    if (args.fla_fuse_norm or args.fla_reuse_rms) and args.backend != "fla":
        parser.error("FLA optimizations require --backend fla")
    if args.fla_reuse_rms and args.kind != "model":
        parser.error("--fla-reuse-rms requires --kind model to measure history reuse")
    if args.output_norm and args.kind != "mixer":
        parser.error("--output-norm is only used by --kind mixer")
    if not torch.cuda.is_available():
        parser.error("a CUDA device is required")

    torch.manual_seed(42)
    step, num_params = make_step(args)
    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    milliseconds = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        for _ in range(args.steps):
            step()
        torch.cuda.synchronize()
        milliseconds.append(1000 * (time.perf_counter() - start) / args.steps)

    median_ms = statistics.median(milliseconds)
    peak_allocated_mib = torch.cuda.max_memory_allocated() / 2**20
    if args.profile:
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=True,
        ) as profile:
            step()
        profile.export_chrome_trace(args.profile)
        print(
            profile.key_averages().table(sort_by="self_device_time_total", row_limit=25),
            file=sys.stderr,
        )
    print(
        json.dumps(
            {
                "args": vars(args),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "device": torch.cuda.get_device_name(),
                "num_params": num_params,
                "source_sha256": {
                    name: hashlib.sha256(
                        (Path(inspect.getfile(AttentionResidual)).parent / name).read_bytes()
                    ).hexdigest()
                    for name in (
                        "attention_residual.py",
                        "_attention_residual_fla.py",
                        "transformer/block.py",
                        "transformer/model.py",
                        "lm_head.py",
                        "functional/patch_loss.py",
                        "../kernels/patch_loss.py",
                    )
                    if (Path(inspect.getfile(AttentionResidual)).parent / name).is_file()
                },
                "ms_per_step": milliseconds,
                "median_ms": median_ms,
                "tokens_per_second": args.batch_size * args.sequence_length * 1000 / median_ms,
                "peak_allocated_mib": peak_allocated_mib,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
