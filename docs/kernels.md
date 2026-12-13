# Kernel notes

Development notes for the hyperconnection Triton kernels in
`lobotomy.modeling.kernels`, with the measurements that motivated the current
implementations. Benchmarks run through `libs/modeling/benchmarks/hyper_mix.py`;
reproduce with the same command for both variants and restore the original
files for the baseline.

## Fused identity-HC read path

`identity_mix` fuses full-state RMS normalization, the combined read/write
projection, the read gate, the write gate, and the identity stream read into one
Triton forward kernel; its backward fuses the projection weight-gradient input,
RMS backward, read/write gate gradients, and the identity stream gradient. It
saves the raw residual, projection weights, gate projections, and one FP32
inverse RMS per token. The gate projection weight gradient still uses one BF16
GEMM; the RMS backward input dot uses `x . (W^T dp) = (W x) . dp / inv_rms`, so
the kernel needs no extra pass to recompute it. `HyperConnection` dispatches to
this kernel for the native-BF16 identity-HC preset, including inside
`torch.compile` regions.

Measured on RTX PRO 6000 Blackwell, PyTorch 2.15.0+cu132, Triton 3.9.0,
torchao 0.15.0, at `--d-model 448 --n-heads 16 --n-kv-heads 2 --head-dim 64
--hidden-size 1120 --virtual-expansion 2 --precision float8-native --compile
--batch-size 64 --sequence-length 2048 --accumulation-steps 4`:

| Variant | Median ms | Peak GiB | Final loss |
| --- | ---: | ---: | ---: |
| Baseline | 2587.13 | 67.84 | 8.5119 |
| Fused | 2405.54 | 63.91 | 8.5210 |

That is 7.0% faster steps and 5.8% less peak memory. A separate pass over the
same machine found native BF16 with `max-autotune-no-cudagraphs` 14.7% faster
than the FP8 baseline (2206.49 ms median, 74.57 GiB peak): at this model size
the FP8 scaling and epilogue kernels cost more than the small BF16 GEMMs save,
and the torchao optional C++ extensions were incompatible. `max-autotune` with
CUDA graphs and `float8-native` with `max-autotune-no-cudagraphs` both fail at
this shape; only `max-autotune-no-cudagraphs` is stable.

Correctness: `test_identity_mix` checks forward output and all first-order
gradients against a reference built from `F.rms_norm`, `F.linear`, and eager
gate math (relative RMS differences about 5e-7 in FP32, 0.35-0.5% in BF16).
Loss trajectories are close but not identical; this is not
training-equivalence evidence.

### Identity-HC backward

Three changes to the backward, measured on an A40 (PyTorch 2.15.0+cu132,
`max-autotune-no-cudagraphs`, BF16 native, width 1024, four streams, 2048
positions):

| Workload | Original | Fused read backward | No temporary | One stream read |
| --- | ---: | ---: | ---: | ---: |
| HC read+update branch, 16x2048 | 9.200 ms | 8.537 ms | 7.843 ms | 7.509 ms |
| 12 layers, two microbatches of 16x2048 | 1347.5 ms | 1311.0 ms | 1283.7 ms | 1265.4 ms |
| Branch peak allocation | 1.319 GiB | 1.319 GiB | 1.069 GiB | 1.069 GiB |

1. The residual gradient is folded into the read backward: `identity_mix`
   returns a zero-copy alias of the residual, and `HyperConnection.update` hands
   it back so autograd does not add the two in a separate pass. The alias only
   applies when `update` receives the exact tensor `read` was given.
2. No normalized-residual temporary: the backward scales the projection
   gradient by the per-row reciprocal RMS instead of writing the normalized
   residual. Rounding the projection gradient rather than the normalized
   residual leaves quantization unchanged (relative RMS error 2.2e-3 versus
   2.1e-3 against fp64), so `test_identity_mix` compares that gradient by
   relative RMS rather than element-wise.
3. The backward reads each stream once into registers, which is bit-identical;
   `_identity_mix_backward` went from 1743 us to 1508 us at 16x2048.

What did not work: eliding power-of-two masks (no effect), row blocking for the
update kernels (within noise), a blocked `tl.dot` projection variant (much
slower than per-row scalar reductions), and sixteen warps with held registers
(slower than eight).

## HC projection prototype

The `projection` variant in `hyper_mix.py` fuses full-state RMS normalization,
BF16 rounding, and the combined identity-HC read/write projection, with a
custom backward that fuses projection input gradients with RMS backward and
recomputes the normalized input for weight gradients. Production dispatch is
unchanged. Measured with `--hc-backend projection` against `--hc-backend
default` on the same machine as above:

| Variant | Median ms | Peak allocated GiB | Final loss |
| --- | ---: | ---: | ---: |
| Default | 2587.56 | 67.84 | 8.3392 |
| Projection | 2576.32 | 59.96 | 8.4377 |

A 7.88 GiB (11.6%) memory improvement with essentially unchanged throughput
(median 0.43% better, mean slightly worse; do not claim a throughput
improvement). Numerical checks against
`F.linear(F.rms_norm(x.float(), (D,), eps).bfloat16(), w)` passed at
`atol=0.04, rtol=0.02`, but loss trajectories differ and higher-order gradients,
noncontiguous inputs, other precisions, and other HC presets are unvalidated.
The prototype assumes contiguous native-BF16 identity-HC inputs with scalar
read/write projections. A normalization-only kernel was slower and used more
memory; fusing the projection forward alone was slower until its input-gradient
computation was fused too.
