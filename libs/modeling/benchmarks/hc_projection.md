# HC projection prototype

The `projection` variant in `hyper_mix.py` fuses full-state RMS normalization,
BF16 rounding, and the combined identity-HC read/write projection. Its custom
backward fuses projection input gradients with RMS backward and recomputes the
normalized input for weight gradients. It saves the residual, projection weights,
and one FP32 inverse RMS per token. Production dispatch is unchanged.

Run the same command with `--hc-backend default` and `--hc-backend projection`:

```sh
python libs/modeling/benchmarks/hyper_mix.py 350m both kernel \
  --d-model 448 --n-heads 16 --n-kv-heads 2 --head-dim 64 \
  --hidden-size 1120 --virtual-expansion 2 \
  --precision float8-native --compile --ablation \
  --batch-size 64 --sequence-length 2048 --accumulation-steps 4 \
  --warmup 5 --steps 20 --hc-backend projection
```

Measured on RTX PRO 6000 Blackwell Server Edition, PyTorch 2.15.0+cu132,
Triton 3.9.0, torchao 0.15.0 (optional C++ extensions reported incompatible):

| Variant | Median ms | Mean ms | Peak allocated GiB | Final loss |
| --- | ---: | ---: | ---: | ---: |
| Default | 2587.56 | 2588.32 | 67.84 | 8.3392 |
| Projection | 2576.32 | 2591.63 | 59.96 | 8.4377 |

This is a memory improvement of 7.88 GiB (11.6%), with essentially unchanged
throughput. Median improves 0.43%, while mean slightly regresses. Do not claim a
throughput improvement from these samples.

Random BF16 forward and first-order gradient comparisons against
`F.linear(F.rms_norm(x.float(), (D,), eps).bfloat16(), w)` at D=1792,
8 outputs, and 4096 tokens passed `atol=0.04, rtol=0.02`. Relative RMS errors
were 6.45e-6 for output, 2.20e-5 for input gradients, and 9.63e-5 for weight
gradients. Separate normalization checks covered D=448,1792,3584. These are
limited numerical checks, not training-equivalence evidence: loss trajectories
differ. Higher-order gradients, noncontiguous inputs, other precisions, and
other HC presets have not been validated. The prototype assumes contiguous
native-BF16 identity-HC inputs with scalar read/write projections.

The normalization-only custom kernel was slower and increased peak memory.
Fusing the projection forward reduced memory but was initially slower; fusing
its input-gradient computation recovered the performance. Forward uses four
warps (0.378 ms versus 0.515 ms with eight); input-gradient backward uses eight
warps (0.648 ms), measured at 131072 tokens.

Earlier remote results used an incorrect FFN width of 2992. Their timing and
OOM conclusions do not describe the requested configuration and are superseded
by the explicit-width measurements above. Remote raw logs are in
`/workspace/lobotomy/benchmark-results/bench-final-{default,projection}.log`.
