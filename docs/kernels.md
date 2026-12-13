# Kernel notes

Implementation notes and benchmark measurements for the hyperconnection Triton
kernels in `lobotomy.modeling.kernels`. Benchmarks are run with
`libs/modeling/benchmarks/hyper_mix.py` (use the same command for both variants
and restore the original files for the baseline).

## Fused identity-HC read path (`identity_mix`)

`identity_mix` fuses full-state RMS normalization, the combined read/write
projection, the read gate, the write gate, and the identity stream read into a
single Triton forward kernel. Its backward kernel fuses the projection
weight-gradient input, RMS backward, read/write gate gradients, and the identity
stream gradient.

- Saved tensors: raw residual, projection weights, gate projections, and one
  FP32 inverse RMS per token.
- The gate projection weight gradient still uses one BF16 GEMM.
- The RMS backward input dot product uses `x . (W^T dp) = (W x) . dp / inv_rms`,
  avoiding an extra pass to recompute it.
- `HyperConnection` dispatches to `identity_mix` for the native-BF16
  `identity_hc` preset, including inside `torch.compile` regions.

### Forward + backward benchmark

Hardware/software: RTX PRO 6000 Blackwell, PyTorch 2.15.0+cu132, Triton 3.9.0,
torchao 0.15.0.

Command flags:
`--d-model 448 --n-heads 16 --n-kv-heads 2 --head-dim 64 --hidden-size 1120
--virtual-expansion 2 --precision float8-native --compile --batch-size 64
--sequence-length 2048 --accumulation-steps 4`

| Variant | Median ms | Peak GiB | Final loss |
| --- | ---: | ---: | ---: |
| Baseline | 2587.13 | 67.84 | 8.5119 |
| Fused (`identity_mix`) | 2405.54 | 63.91 | 8.5210 |

Result: 7.0% faster step time and 5.8% lower peak memory.

Additional findings on the same machine:

- Native BF16 with `max-autotune-no-cudagraphs` was 14.7% faster than the FP8
  baseline (2206.49 ms median, 74.57 GiB peak): at this model size, FP8 scaling
  and epilogue kernels cost more than the small BF16 GEMMs save, and torchao's
  optional C++ extensions were incompatible.
- `max-autotune` with CUDA graphs and `float8-native` with
  `max-autotune-no-cudagraphs` both failed at this shape; only
  `max-autotune-no-cudagraphs` with BF16 was stable.

**Correctness**: `test_identity_mix` checks forward outputs and all first-order
gradients against a reference built from `F.rms_norm`, `F.linear`, and eager
gate math (relative RMS difference ~5e-7 in FP32, 0.35-0.5% in BF16). Loss
trajectories are close but not identical; this is not evidence of training
equivalence.

### Backward optimizations

Measured on an A40 (PyTorch 2.15.0+cu132, `max-autotune-no-cudagraphs`,
native BF16, width 1024, 4 streams, sequence length 2048):

| Workload | Original | Fused read backward | No temporary | One stream read |
| --- | ---: | ---: | ---: | ---: |
| HC read+update branch, 16x2048 | 9.200 ms | 8.537 ms | 7.843 ms | 7.509 ms |
| 12 layers, 2 microbatches of 16x2048 | 1347.5 ms | 1311.0 ms | 1283.7 ms | 1265.4 ms |
| Branch peak allocation | 1.319 GiB | 1.319 GiB | 1.069 GiB | 1.069 GiB |

1. **Folded residual gradient**: `identity_mix` returns a zero-copy alias of
   the residual, and `HyperConnection.update` passes it back so autograd does
   not add the two gradients in a separate pass. This applies only when `update`
   receives the exact tensor passed to `read`.
2. **Removed normalized-residual temporary**: backward scales the projection
   gradient by the per-row reciprocal RMS instead of materializing the
   normalized residual. Rounding the projection gradient instead of the
   normalized residual gives equivalent quantization error (relative RMS error
   2.2e-3 vs. 2.1e-3 against FP64), so `test_identity_mix` checks that gradient
   by relative RMS rather than element-wise.
3. **Single stream read**: backward loads each stream once into registers
   (bit-identical), reducing `_identity_mix_backward` from 1743 us to 1508 us at
   16x2048.

Approaches that did **not** help: eliding power-of-two masks (no effect), row
blocking for update kernels (within noise), a blocked `tl.dot` projection
variant (much slower than per-row scalar reductions), and 16 warps with held
registers (slower than 8).

## HC projection prototype

The `projection` variant in `hyper_mix.py` fuses full-state RMS normalization,
BF16 rounding, and the combined identity-HC read/write projection, with a custom
backward that fuses projection input gradients with RMS backward and recomputes
the normalized input for weight gradients. Production dispatch does not use this
prototype.

Measured with `--hc-backend projection` vs. `--hc-backend default` on the same
RTX PRO 6000 Blackwell setup:

| Variant | Median ms | Peak allocated GiB | Final loss |
| --- | ---: | ---: | ---: |
| Default | 2587.56 | 67.84 | 8.3392 |
| Projection | 2576.32 | 59.96 | 8.4377 |

Result: 7.88 GiB (11.6%) lower peak memory with effectively unchanged throughput
(median 0.43% faster, mean slightly slower).

- Numerical checks against
  `F.linear(F.rms_norm(x.float(), (D,), eps).bfloat16(), w)` passed at
  `atol=0.04, rtol=0.02`, though loss trajectories differ.
- Higher-order gradients, noncontiguous inputs, other precisions, and other HC
  presets are not validated.
- Assumes contiguous native-BF16 `identity_hc` inputs with scalar read/write
  projections.
- A normalization-only kernel was slower and used more memory; fusing the
  projection forward alone was also slower until its input-gradient computation
  was fused.
