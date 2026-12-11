# Fused identity-HC read path

`identity_mix` fuses full-state RMS normalization, the combined read/write
projection, the read gate, the write gate, and the identity stream read into one
Triton forward kernel. Its backward kernel fuses the projection weight gradient
input, RMS normalization backward, read/write gate gradients, and the identity
stream gradient. It saves the raw residual, projection weights, gate
projections, and one FP32 inverse RMS per token.

The gate projection weight gradient still uses one BF16 GEMM. The RMS backward
input dot uses the identity

    x . (W^T dp) = (W x) . dp / inv_rms

so the backward kernel does not need a separate pass to recompute that dot.

`HyperConnection` dispatches to this kernel for the native-BF16 identity-HC
preset, including inside `torch.compile` regions. The existing custom
`stream_update` kernel is also enabled inside compiled regions.

## Benchmarks

Hardware: RTX PRO 6000 Blackwell Server Edition, PyTorch 2.15.0+cu132,
Triton 3.9.0, torchao 0.15.0. The remote `torchao` optional C++ extensions are
incompatible, but tensorwise FP8 training runs.

Run from `/workspace/lobotomy`:

```sh
python libs/modeling/benchmarks/hyper_mix.py 350m both kernel \
  --d-model 448 --n-heads 16 --n-kv-heads 2 --head-dim 64 \
  --hidden-size 1120 --virtual-expansion 2 \
  --precision float8-native --compile --ablation \
  --batch-size 64 --sequence-length 2048 --accumulation-steps 4 \
  --warmup 3 --steps 20 --hc-backend default
```

A/B measurements from the same machine and command, with the original files
restored for the baseline:

| Variant | Median ms | Mean ms | Peak GiB | Final loss |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 2587.13 | 2587.08 | 67.84 | 8.5119 |
| Fused | 2405.54 | 2405.77 | 63.91 | 8.5210 |

The median step time drops by 181.6 ms (7.0%). Peak allocated memory drops by
3.93 GiB (5.8%).

A 10-step run of the final refactored code measured 2405.68 ms median and
63.91 GiB peak.

Raw logs are on the remote at
`/workspace/lobotomy/benchmark-results/opt-ab-baseline.log`,
`opt-ab-fused.log`, `opt-final.log`, and `opt-final-refactor.log`.

## Correctness

The direct kernel test and the HyperConnection tests pass:

```sh
python -m pytest -q libs/modeling/tests/kernels/cuda/hyper_mix_test.py \
  libs/modeling/tests/nn/transformer/hyper_connection_test.py
# 90 passed
```

The new `test_identity_mix` checks forward output and all first-order gradients
against a reference built from `F.rms_norm`, `F.linear`, and the eager gate
math. Relative RMS differences are about 5e-7 in FP32 and 0.35% to 0.5% in
BF16, consistent with BF16 rounding differences in the gate projection and
reduction order. Loss trajectories are close but not identical; this is not
training-equivalence evidence.

## What did not work

A blocked row variant using `tl.dot` for the 8-output projection and the
projection gradient input was much slower than the per-row scalar reduction
(about 49 ms versus 5.2 ms per forward/backward/update call in the microbench).
It was removed. The per-row kernels use four warps for both forward and
backward; eight warps was slightly slower.
## Precision and compile mode

The FP8 path is slower than BF16 on this machine with torchao 0.15.0. The
optional torchao C++ extensions are incompatible with the installed torch
version, and the FP8 scaling and epilogue kernels cost more than the small
BF16 GEMMs save at this model size. 20-step runs of the same command:

| Precision | Compile mode | Median ms | Mean ms | Peak GiB | Final loss |
| --- | --- | ---: | ---: | ---: | ---: |
| float8-native | default | 2405.54 | 2405.77 | 63.91 | 8.5210 |
| native (BF16) | default | 2255.52 | 2255.68 | 74.57 | 8.5596 |
| native (BF16) | max-autotune-no-cudagraphs | 2206.49 | 2206.80 | 74.57 | 8.5570 |

Relative to the original FP8 baseline at 2587.13 ms, the BF16
`max-autotune-no-cudagraphs` run is 14.7% faster. Peak memory rises from
67.84 GiB to 74.57 GiB, which still fits in the 95 GiB device.

`max-autotune` with CUDA graphs fails with overwritten CUDAGraph tensor outputs.
`float8-native` with `max-autotune-no-cudagraphs` fails with an illegal memory
access. `max-autotune-no-cudagraphs` with BF16 is stable.

This is a precision tradeoff, not a training-equivalence result. The loss after
20 steps is 8.5570 for BF16 versus 8.5210 for FP8. Use BF16 when the memory
headroom is acceptable.

## Smaller kernel tuning results

- FlexAttention launch options (`BLOCK_M`, `BLOCK_N`, backward block sizes,
  warps, stages) were all within measurement noise for the full-attention
  shape at batch 32: about 297 ms for every configuration. The default
  autotuning was not changed.
- Postmix backward block size 2 was about 1.9% faster than block size 4.
  Expand-query block size 128 was within noise of 32. Update warp counts 1, 2,
  4, and 8 were within 1% of each other. These savings are small enough that
  the production block sizes were left unchanged.

New logs on the remote:

- `/workspace/lobotomy/benchmark-results/opt-native-bf16-20.log`
- `/workspace/lobotomy/benchmark-results/opt-native-maxautotune-nocg-20.log`
- `/workspace/lobotomy/benchmark-results/opt-native-profile.log`
- `/workspace/lobotomy/benchmark-results/opt-fp8-maxautotune-nocg.log`

## Further experiments after the first pass

- Sliding-window FlexAttention mask block size 128 was slower than the SM120
  default of 64: 2239.19 ms versus 2206.49 ms median. The default was kept.
- `compile_mode="reduce-overhead"` fails with the same overwritten CUDAGraph
  tensor error as `max-autotune`. Only `max-autotune-no-cudagraphs` is stable.
- Wrapping query expansion in `torch.library.custom_op` removed a graph break
  but slowed the step to 2403.10 ms, so it was reverted.
- The current best synthetic configuration is BF16 native,
  `max-autotune-no-cudagraphs`, 64 sequences per microbatch, 4 accumulation
  steps, and the fused identity-HC kernels.

## Identity-HC backward: three changes

Measured on an A40 (PyTorch 2.15.0+cu132, Triton 3.9.0,
`max-autotune-no-cudagraphs`, BF16 native, width 1024, four streams, 2048
positions). The production RTX PRO 6000 numbers above are not repeated here.

| Workload | Original | Read backward fused | No temporary | One stream read |
| --- | ---: | ---: | ---: | ---: |
| HC read+update branch, 16x2048 | 9.200 ms | 8.537 ms | 7.843 ms | 7.509 ms |
| One transformer block, 16x2048 | 49.389 ms | 47.930 ms | 46.691 ms | 46.338 ms |
| 12 layers, two microbatches of 16x2048 | 1347.5 ms | 1311.0 ms | 1283.7 ms | 1265.4 ms |
| Branch peak allocation | 1.319 GiB | 1.319 GiB | 1.069 GiB | 1.069 GiB |

Median of 20 to 30 unprofiled iterations after warmup; run-to-run standard
deviation was 0.1 ms to 0.3 ms for the small workloads and 2.2 ms for the
12-layer model.

### 1. Residual gradient folded into the read backward

The fused read wrote a full residual-gradient tensor and the matching stream
update returned the incoming residual gradient unchanged, so autograd added the
two in a separate pass over the whole stream state, once per hyperconnection.
`identity_mix(..., passthrough=True)` now also returns a zero-copy alias of the
residual. `HyperConnection.read` puts that alias in the `HyperWrite` handle, and
`HyperConnection.update` uses it as its residual input when it is handed the same
state that `read` saw. The update's residual gradient then arrives at
`_IdentityMix.backward` as a third output gradient, and `_identity_mix_backward`
adds it while writing `DX`. The alias only replaces the residual when `update`
receives the exact tensor `read` was given, so a caller passing a different state
keeps the previous behaviour.

At this shape the separate add cost 1.33 ms (compiled, inside one graph) and
1.42 ms (eager, across the FlexAttention graph break), and the extra load inside
the kernel cost about 0.57 ms. A trace of the compiled block shows both adds are
gone and no copy replaced them.

### 2. No normalized-residual temporary

`_identity_mix_backward` used to write the normalized residual for the gate
projection weight gradient, which then read it back in one GEMM. The
normalization is just the residual scaled by one reciprocal RMS per row, so
scaling the much smaller projection gradient by that factor instead contracts the
raw residual and drops the full-size temporary and its allocation.

Rounding the projection gradient rather than the normalized residual changes the
weight gradient's last bits. Evaluated against the same contraction in fp64, the
old path's relative RMS error is 2.1e-3 and the new path's 2.2e-3, so the
quantization is unchanged rather than worse. Every other gradient comes from
unchanged arithmetic. `test_identity_mix` and
`test_identity_hyperconnection_fused_gradients` therefore compare the projection
weight gradient by relative RMS instead of element-wise: entries that cancel to
near zero carry the whole contraction's absolute rounding error, so an
element-wise relative bound on them measures nothing.

### 3. Reading each stream once

The backward revisited the residual twice: once to build the gate gradients and
`dp`, and once for the projection term that needs the completed `dp`. The stream
values are now loaded once and kept in registers, which is bit-identical and
saves a second pass over 256 MiB. `_identity_mix_backward` went from 1743 us to
1508 us at 16x2048, about 73% of the A40's 696 GB/s for the 768 MiB it streams.

Sixteen warps beat the current eight when the residual is read twice (3.40 vs
3.50 ms for read plus backward); with the registers held it is slower (3.46 vs
3.23), so the launch configuration is left at eight.

## What did not work in the identity-HC backward

- **Eliding the `d < D` masks** on loads and stores when `D` is a power of two.
  Timing was unchanged within noise (3.25 to 3.28 ms), so Triton already folds
  them, and eliding every mask in the file was consistently slower.
- **Row blocking**, processing several rows per program, for `update_kernel` and
  `update_backward_kernel`. Two, four and eight rows per program all landed
  within noise of one (1.82 to 1.84 ms for update forward plus backward). Both
  kernels are already at 70% to 80% of the A40's memory bandwidth.
- **`max-autotune` cross-process gradient comparison.** Two runs of the
  *unmodified* code differed on 23 of 35 gradient tensors, because the
  FlexAttention backward autotuned differently in each process. Compare gradients
  within one process, or fix the autotune cache, before drawing conclusions from
  a multi-process A/B.
- **`max-autotune` with CUDA graphs** could not be exercised on this node for
  either version: it fails with the overwritten-CUDAGraph-tensor error for a
  plain residual-stream block as well.
