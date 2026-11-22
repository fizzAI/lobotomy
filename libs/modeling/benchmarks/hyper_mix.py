"""Benchmark training steps: python hyper_mix.py SHAPE VARIANT MODE [options].

The FLA HC backend needs a newer FLA revision than the project pin. Set
FLA_DISABLE_BACKEND_DISPATCH=1 to measure its Triton kernels without graph breaks,
or FLA_GLUON=1 to measure the public Gluon backend.
"""

import argparse
import contextlib
import os
import statistics
import time
from collections import defaultdict

import torch
import torch.nn.functional as F

from lobotomy.modeling.nn.attention import (
    AttentionBackendName,
    AttentionType,
    GateConfig,
    SlidingWindowAttentionConfig,
    VirtualHeadAttention,
)
from lobotomy.modeling.nn.hyper_connection import HyperConnection, HyperConnectionConfig
from lobotomy.modeling.nn.hyper_connection.connection import HyperWrite
from lobotomy.modeling.nn.transformer import TransformerConfig
from lobotomy.runtime.dtypes import DType


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("shape", choices=("50m-v2", "350m"))
    parser.add_argument("variant", choices=("hc", "vha", "both"))
    parser.add_argument(
        "mode", choices=("baseline", "read", "update", "premix", "postmix", "kernel")
    )
    parser.add_argument(
        "--precision",
        choices=("mixed", "native", "float8", "float8-native"),
        default="mixed",
    )
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--compile-mode", default="default")
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument(
        "--hc-backend", choices=("default", "triton", "fla", "projection"), default="default"
    )
    parser.add_argument("--profile", action="store_true")
    parser.add_argument(
        "--attention-backend", choices=("torch", "flex", "flash_4"), default="flex"
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--sequence-length", type=int, default=2048)
    parser.add_argument("--accumulation-steps", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--d-model", type=int)
    parser.add_argument("--n-heads", type=int)
    parser.add_argument("--n-kv-heads", type=int)
    parser.add_argument("--head-dim", type=int, default=32)
    parser.add_argument("--hidden-size", type=int)
    parser.add_argument("--virtual-expansion", type=int)
    args = parser.parse_args()

    torch.manual_seed(42)
    d, heads, kv_heads = (384, 8, 2) if args.shape == "50m-v2" else (896, 28, 7)
    if args.ablation and args.shape == "50m-v2":
        heads = 32
    d = args.d_model or d
    heads = args.n_heads or heads
    kv_heads = args.n_kv_heads or kv_heads
    native = args.precision in ("native", "float8-native")
    if args.hc_backend == "triton" and args.ablation and not native:
        parser.error(
            "the Triton identityHC benchmark requires matching residual and gate dtypes"
        )
    sliding = (
        SlidingWindowAttentionConfig(
            pattern=[128, 128, -1],
            force_full_attention_on_first_layer=False,
            force_full_attention_on_last_layer=True,
        )
        if args.ablation
        else None
    )
    config = TransformerConfig.llama_like(
        d_model=d,
        vocab_size=16384,
        n_layers=18,
        n_heads=heads,
        n_kv_heads=kv_heads,
        head_dim=args.head_dim,
        qk_norm=True,
        layer_norm_eps=1e-6,
        hidden_size_multiplier=2.46875 if d == 384 else 2.5,
        hidden_size_multiple_of=16 if d == 384 else 256,
        attn_backend=AttentionBackendName(args.attention_backend),
        dtype=DType.bfloat16 if native else DType.float32,
        tie_word_embeddings=True,
        gate=GateConfig() if args.ablation else None,
        sliding_window=sliding,
        residual_dtype=DType.bfloat16 if args.ablation else None,
        hyper_connection=HyperConnectionConfig.preset("identity_hc")
        if args.variant in ("hc", "both")
        else None,
    )
    if args.variant in ("vha", "both"):
        config.block.sequence_mixer.name = AttentionType.virtual
        if args.ablation:
            config.block.sequence_mixer.virtual_expansion = 4
    if args.ablation:
        from lobotomy.modeling.nn.lm_head import LMLossImplementation

        config.block.sequence_mixer.use_attention_sink = True
        config.lm_head.loss_implementation = LMLossImplementation.fused_linear
        if args.shape == "50m-v2":
            config.block.feed_forward.hidden_size = 2256
    import lobotomy.modeling.kernels.hyper_mix as mix

    if args.mode in ("baseline", "read", "update"):

        def reference_identity_read(
            x, projections, read_base, write_base, read_scale, write_scale
        ):
            n = read_base.numel()
            read_logits, write_logits = projections.split(n, dim=-1)
            read = (
                read_logits.unflatten(-1, (n, 1)) * read_scale + read_base
            ).sigmoid()
            write = (
                2
                * (
                    write_logits.unflatten(-1, (n, 1)) * write_scale + write_base
                ).sigmoid()
            )
            return (read * x.unflatten(-1, (n, x.shape[-1] // n))).sum(-2), write

        mix.identity_read = reference_identity_read
    if args.mode in ("baseline", "update"):
        mix.scalar_read = lambda x, gate: (x * gate).sum(-2)
    if args.mode in ("baseline", "read"):
        mix.stream_update = lambda residual, output, write: (
            residual.unflatten(-1, (write.shape[-2], output.shape[-1]))
            + (write * output.unsqueeze(-2)).to(residual.dtype)
        ).flatten(-2)
    if args.mode in ("baseline", "postmix"):
        VirtualHeadAttention._expand_queries = lambda self, q, batch_size, seq_len: (
            torch.einsum(
                "btid,gde->btgie",
                q.reshape(batch_size, seq_len, self.n_physical_heads, self.head_dim),
                self.premix,
            ).reshape(batch_size, seq_len, -1)
        )
    if args.mode in ("baseline", "premix"):
        VirtualHeadAttention._mix_attention = lambda self, att: (
            att
            + torch.einsum(
                "btrd,hr->bthd",
                torch.einsum("bthd,hr->btrd", att, self.postmix_a),
                self.postmix_b,
            )
        )

    if args.hc_backend != "default":
        if args.variant not in ("hc", "both"):
            parser.error("--hc-backend requires a hyperconnection model")
        if args.hc_backend == "projection":
            if not native or not args.ablation:
                parser.error("projection requires native precision and --ablation")
            from hc_projection import project
        if args.hc_backend == "fla":
            try:
                from fla.ops.hc import fused_hc_post, fused_hc_pre
            except ImportError as exc:
                raise RuntimeError(
                    "FLA's HC kernels require a newer flash-linear-attention revision "
                    "than the project's current optional dependency pin"
                ) from exc
            print(
                "FLA HC:",
                f"dispatch_disabled={os.environ.get('FLA_DISABLE_BACKEND_DISPATCH', '0')}",
                f"gluon={os.environ.get('FLA_GLUON', '0')}",
                flush=True,
            )

        def hc_read(self, residual):
            n, d = self.config.streams, self.d_model
            normalized = (
                residual if args.hc_backend == "projection" else
                F.rms_norm(residual.float(), (n * d,), eps=self.config.eps)
            )
            weights = torch.cat(
                (self.read_gate.projection.weight, self.write_gate.projection.weight), 0
            )
            projections = (
                project(residual, weights, self.config.eps)
                if args.hc_backend == "projection"
                else F.linear(normalized.to(weights.dtype), weights)
            )
            if args.hc_backend == "triton":
                mixed, write = mix.identity_read(
                    residual,
                    projections,
                    self.read_gate.base,
                    self.write_gate.base,
                    self.read_gate.scale,
                    self.write_gate.scale,
                )
            else:
                read_logits, write_logits = projections.split(n, -1)
                read = self.read_gate(normalized, projected=read_logits)
                write = self.write_gate(normalized, projected=write_logits)
                mixed = (
                    (residual.unflatten(-1, (n, d)) * read).sum(-2)
                    if args.hc_backend == "projection"
                    else fused_hc_pre(residual.unflatten(-1, (n, d)), read.squeeze(-1))
                )
            return mixed, HyperWrite(write, None)

        def hc_update(self, residual, output, handle):
            if args.hc_backend == "triton":
                return mix.stream_update(residual, output, handle.gate)
            return fused_hc_post(
                residual.unflatten(-1, (self.config.streams, self.d_model)),
                output,
                handle.gate.squeeze(-1),
            ).flatten(-2)

        HyperConnection.read = hc_read
        if args.hc_backend != "projection":
            HyperConnection.update = hc_update

    if args.hidden_size is not None:
        config.block.feed_forward.hidden_size = args.hidden_size
    if args.virtual_expansion is not None:
        config.block.sequence_mixer.virtual_expansion = args.virtual_expansion
    print(config, flush=True)
    model = config.build(init_device="cuda")
    model.init_weights()
    model.train()
    if args.precision in ("float8", "float8-native"):
        from lobotomy.modeling.float8 import AOFloat8LinearRecipe, Float8Config

        model.apply_fp8(Float8Config(ao_recipe=AOFloat8LinearRecipe.tensorwise))
        converted = sum(type(m).__name__ == "Float8Linear" for m in model.modules())
        if not converted:
            raise RuntimeError("No linear layers were converted to float8")
        print(f"float8 linear layers: {converted}", flush=True)
    if args.compile:
        model.apply_compile(mode=args.compile_mode)
    if args.ablation:
        from lobotomy.train.optim import MuonConfig

        optimizer = MuonConfig(
            lr=0.02,
            aux_lr=0.002,
            betas=(0.9, 0.95),
            weight_decay=0.0,
            weight_decay_mode="hyperball",
            adam_weight_decay_mode="none",
        ).build(model)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, foreach=True)
    ids = torch.randint(
        0,
        config.vocab_size,
        (args.accumulation_steps, args.batch_size, args.sequence_length),
        device="cuda",
    )

    def step():
        optimizer.zero_grad(set_to_none=True)
        for microbatch in ids:
            with (
                (
                    torch.profiler.record_function("model_forward")
                    if args.profile
                    else contextlib.nullcontext()
                ),
                (
                    torch.autocast("cuda", dtype=torch.bfloat16)
                    if not native
                    else contextlib.nullcontext()
                ),
            ):
                if args.ablation:
                    loss = model(
                        microbatch,
                        labels=microbatch.roll(-1, 1),
                        return_logits=False,
                        z_loss_multiplier=1e-5,
                    ).loss
                else:
                    logits = model(microbatch)
                    loss = F.cross_entropy(
                        logits[:, :-1].float().reshape(-1, config.vocab_size),
                        microbatch[:, 1:].reshape(-1),
                    )
            with (
                torch.profiler.record_function("model_backward")
                if args.profile
                else contextlib.nullcontext()
            ):
                (loss / args.accumulation_steps).backward()
        with (
            torch.profiler.record_function("optimizer_step")
            if args.profile
            else contextlib.nullcontext()
        ):
            if args.ablation:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        return loss

    for _ in range(args.warmup):
        loss = step()
    torch.cuda.synchronize()
    if args.profile:
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as prof:
            step()
            torch.cuda.synchronize()
        totals = defaultdict(lambda: [0.0, 0])
        for event in prof.events():
            if (
                event.device_type == torch.autograd.DeviceType.CUDA
                and event.name
                not in ("model_forward", "model_backward", "optimizer_step")
            ):
                totals[event.name][0] += event.time_range.elapsed_us()
                totals[event.name][1] += 1
        print("GPU kernels by total time:", flush=True)
        for name, (elapsed, count) in sorted(
            totals.items(), key=lambda item: -item[1][0]
        )[:45]:
            print(f"{elapsed / 1000:9.3f} ms {count:6d} {name}", flush=True)
        print(
            prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=30),
            flush=True,
        )
        return
    samples = []
    for _ in range(args.steps):
        start = time.perf_counter()
        loss = step()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1000)
    print(
        f"{args.shape} {args.variant} {args.mode} {args.precision} {args.attention_backend} "
        f"compiled={args.compile} ablation={args.ablation} hc_backend={args.hc_backend} "
        f"batch={args.batch_size} sequence={args.sequence_length} "
        f"accumulation={args.accumulation_steps} median_ms={statistics.median(samples):.2f} "
        f"mean_ms={statistics.mean(samples):.2f} loss={loss.item():.4f} "
        f"peak_gib={torch.cuda.max_memory_allocated() / 1024**3:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
