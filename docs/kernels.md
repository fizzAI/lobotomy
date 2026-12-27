# Kernel notes

Hand-written Triton kernels live under `lobotomy.modeling.kernels`, split into
per-accelerator subpackages:

- `lobotomy.modeling.kernels.cuda`: kernels targeting CUDA GPUs.
- `lobotomy.modeling.kernels.npu`: kernels targeting Ascend NPUs.
- `lobotomy.modeling.kernels._triton`: runtime target detection
  (`has_npu_triton()` checks that the active Triton driver targets an NPU,
  rather than just checking whether `triton` imports).

A dispatch site asks `npu_triton_ready(name)` rather than `has_npu_triton()`: the
answers are the same, but the former logs one warning per kernel when Triton
cannot run it, and the site then uses the native torch path. Without that, an
install whose `triton-ascend` is missing or built for another device loses the
kernels silently, and the only symptom is a slower step.

## Ascend NPU kernels (`lobotomy.modeling.kernels.npu`)

Ascend kernels are designed around two hardware constraints: a small unified
buffer per core (requiring smaller working tiles than a CUDA SM register file)
and high per-program launch overhead (favoring one program per block of tokens
rather than one per token).

### Dispatcher registration (`_dispatch.py`)

`npu_op` registers functional Triton kernels directly under `torch.ops.lobotomy`
for the `PrivateUse1` dispatch key used by `torch-npu`. This keeps Triton
launches opaque to `torch.compile` without the per-call output-aliasing checks
of `torch.library.custom_op`. Functional schemas are verified in tests with
`torch.library.opcheck`.

### Blocked RMSNorm (`rms_norm.py`)

`fused_rms_norm` replaces native RMS normalization for `nn.RMSNorm` and
hyperconnection gate normalization on Ascend, where the native backward
reduction runs at a small fraction of memory bandwidth and fuses poorly under
`torch.compile`.

- Processes a block of tokens per program, sized from the row width so FP32
  working tiles fit in the unified buffer.
- Accumulates in FP32 and rounds outputs back to the input dtype (matching
  `rms_norm(x.float()).to(bfloat16)` within ~1 BF16 ULP).
- Saves reciprocal RMS from forward at row widths of 1024 and above, avoiding a
  second reduction in backward; narrower rows recompute it from the input.
- For narrow BF16 rows with a BF16 affine weight (width up to 512), uses
  torch-npu's fused `npu_rms_norm` when available: its forward and backward are
  faster than the Triton block kernel there, while wider rows keep the Triton
  reduction.
- When the optional Ascend C library is built, contiguous BF16 rows above width
  512 up to 2048 (with width and row count multiples of 16) pair `npu_rms_norm`
  forward (or `ascendc_rms_norm_forward` without a weight) with
  `ascendc_rms_norm_backward` (`libs/modeling/csrc/ascendc/rms_norm.asc`),
  which uses the saved FP32 reciprocal RMS and reduces weight-gradient partials
  deterministically on core 0 after `SyncAll<true>()`.
- Computes affine weight gradients via deterministic per-block partials reduced
  on the host in the Triton fallback (avoiding non-deterministic atomics).

### Fused gate normalization and projection (`gate_norm.py`)

`fused_rms_norm_linear` serves the hyperconnection full-state gate, where the
normalized residual only feeds a small projection to scalar read/write gates.
By linearity, the projection runs on the unnormalized residual and the inverse
RMS scales the tiny output. A read-only reduction kernel computes the inverse
RMS, and backward folds the RMS derivative into one elementwise kernel over the
state instead of materializing a full-width normalized copy and a full-width
projection gradient.

### Fused full-logits cross-entropy and z-loss (`cross_entropy.py`)

`cross_entropy_sums` computes cross-entropy (with `ignore_index`) and the row
log-normalizer (used by the caller for z-loss) over full `(tokens, vocab)`
logits in a single streaming pass per direction.

- Streams across the vocabulary dimension in column chunks (`BT=4`, `BV=1024`)
  using online log-sum-exp so working tiles fit in the unified buffer.
- Switches to 64-bit offsets automatically when the logits tensor exceeds signed
  int32 indexing.
- Backward recomputes `p = exp(x - log_z)` in one pass and writes the combined
  cross-entropy and log-normalizer gradient directly.
- Reduces per-block cross-entropy partials deterministically on the host.

### Four-stream scalar hyperconnections (`hyper_mix.py`)

Fused forward and backward kernels for 4-stream scalar hyperconnection reads
and writes on Ascend. Each program processes a block of tokens across all four
streams, and both backward kernels reduce gate gradients over channels without
materializing a state-sized FP32 product in device memory.

`identity_read` is the fused read path for the `identity_hc` preset. It computes
the scalar read and write gates from precomputed gate projections, applies the
read gate to every stream, and returns the mixed residual and write gate in one
forward kernel. Its backward kernel recomputes the gates, writes the residual
and projection gradients directly, and accumulates the base and scale gradients
in a per-token partial reduced on the host. Both directions are registered as
custom operators with fake tensors and autograd, so they run under eager
execution and `torch.compile` for FP32 and BF16 tensors (including mixed FP32
residuals with BF16 projections). The hyperconnection fusion layer selects this
kernel after the combined projection on NPU, alongside the CUDA identity
hyperconnection path.

When the optional Ascend C library is built, the whole identity-HC read path is
also available as a fully fused MIX kernel in
`libs/modeling/csrc/ascendc/ihc_fused.asc`. The forward kernel computes the
reciprocal RMS in AIV cores while AIC cores compute `X @ W^T` on the Cube unit,
then AIV cores scale the projections, evaluate and write the gates, and reduce
the read streams after one full MIX barrier. The backward kernel runs in AIV and
AIC stages: for BF16, stage 1 computes the gates, projection gradients,
base/scale partials, and `d_raw`, then after one full MIX barrier AIV computes
`dP @ W` directly via normalized FP16 `Axpy` (scaling `W` and per-row `dP` into
`[-1, 1]` before accumulation) in parallel with AIC computing `d_raw^T @ X`,
combining the projection/RMS and stream-read gradients without writing or
reading `grad_x` twice through global memory. For FP32, AIV and AIC keep two
MIX-barrier-separated stages so AIC computes both `dP @ W` and `d_raw^T @ X`. The Ascend C path supports four streams, matching FP32 or BF16
residual/weight/gate dtypes, row counts that are multiples of 16, and flattened
4-stream widths (`residual.shape[-1]`) up to 4096 that are multiples of 256. It
is disabled while NPU autocast is enabled. It returns a zero-copy
`passthrough` alias of `residual` so `HyperConnection.update` folds its
residual gradient directly into `ihc_backward` (eliminating the separate
residual-gradient add kernel). It is registered with autograd and is selected
by `fusion.run_identity_mix` ahead of the projection plus `identity_read` path;
unsupported shapes, autocast, missing Ascend C builds, and CUDA keep their
existing paths.

The scalar read and stream-update kernels support row widths from 64 to 2048,
including the non-multiple-of-128 widths used by the smaller model shapes.

When the optional Ascend C library is built, the `stream_update` backward
reduction for contiguous BF16 4-stream tensors (width a multiple of 16 up to
2048, row count a multiple of 16) runs in
`libs/modeling/csrc/ascendc/stream_update.asc`. It reads `dy` and `output` once
to produce both `d_output` and `d_gate` (using a strided `Add` fold and one
`WholeReduceSum` at width 768) and is enabled under `torch.compile` for widths
768 and 1024.

### Full-precision split-half RoPE (`rope.py`)

`_rotate_heads` applies split-half rotary embeddings in FP32 on contiguous BF16
Ascend attention heads (head dim 64 or 128), using token blocks of 8 for 8 or
16 heads and 32 for 2 or 4 heads, and reusing the same kernel with transposed
rotation matrices for backward.

### Fused ReLU^2 (`relu2.py`)

`relu2` replaces `torch.nn.functional.relu(x).square()` with one Ascend C
elementwise kernel when the optional Ascend C library is built. The backward
kernel recomputes the activation from the saved input in the vector unit and
produces `2 * relu(x) * dy`, avoiding the extra global-memory passes that the
composite PyTorch expression emits. It supports contiguous FP32 and BF16 tensors whose element count is a positive
multiple of 16, and falls back to the PyTorch expression for other shapes,
layouts, or when the library is unavailable. Higher-order gradients (when
autograd is enabled inside backward) also use the composite expression.

### BF16 SwiGLU (`swiglu.py`)

Fused SwiGLU for contiguous BF16 gate and linear projections on Ascend.
Recomputes SiLU in backward instead of saving a third hidden-width activation
per feed-forward layer, while preserving the BF16 rounding points between SiLU,
the product, and the backward gradient. Falls back to PyTorch ops when
higher-order gradients are requested (`torch.is_grad_enabled()` in backward).

### Blocked Jacobi eigendecomposition (`eigh.py`)

`blocked_jacobi_eigh` replaces `torch.linalg.eigh` for the symmetric FP32 covariance
matrices that FOAM diagonalizes on Ascend. PyTorch has no NPU implementation of
`eigh`, so the native path copies the matrix to the CPU, computes there, and copies the
eigenvectors back on every refresh.

The kernel splits the matrix into blocks (16x16 for moderate widths, 32x32 above
704 columns in the Triton path) and runs block Jacobi sweeps with disjoint block pairs in
parallel. Each pair diagonalizes its 2B x 2B submatrix with parallel cyclic Jacobi
rotations, then applies the block rotation to the full matrix and the accumulated
eigenvectors through tiled matrix products. One Newton-Schulz step re-orthogonalizes each
accumulated rotation. The matrix is padded to an even number of blocks with zero rows and
columns, and the padded entries are dropped before sorting. Eigenvalues are returned in
ascending order, matching `torch.linalg.eigh`.

When the optional Ascend C library is built (`python tools/build_ascendc.py`), the
32x32 tile solve, Newton-Schulz orthonormalization, and global block applies run in one
fused MIX kernel in `libs/modeling/csrc/ascendc/eigh_fused.asc`. For approximate preconditioner bases, `blocked_jacobi_eigh(..., tolerance=...)`
launches one sweep at a time and stops once the off-diagonal Frobenius ratio
falls below the requested tolerance on the Ascend C path (the Triton fallback
always runs fixed sweeps); FOAM passes its refresh tolerance through when it is
nonzero, while a zero tolerance keeps the exact fixed-sweep path. The kernel runs at a
1:2 AIC/AIV ratio: AIV cores keep the Jacobi schedule tables and 32x16 tiles in UB with
static tensor programming, explicit UB byte offsets, 384-byte bank spacing, and
FusedMulAdd row/column mixes, while AIC cores use explicit ND2NZ/LoadData/Mmad/Fixpipe
tiling and transposed loads for the left apply. AIV and AIC iterate over every sweep and
round inside the same launch, synchronized by full MIX barriers (`SyncAll<false>()`); the
AIV schedule tables are loaded once per launch instead of once per round. The tile solve
writes both each rotation and its transpose for the Cube phases. The block-apply tiles
and sweep count adapt to the padded width. Without the library, `blocked_jacobi_eigh`
uses the Triton implementation described above.

### C++/ACLNN extensions (`csrc/aclnn`)

C++ kernels that call CANN ACLNN APIs are built as an optional PyTorch extension on the
Ascend host. The build requires a C++20 compiler, CANN headers and libraries, and matching
`torch` and `torch-npu` installations. Source your CANN environment first, then run:

```bash
python tools/build_aclnn.py
```

The script discovers CANN through `ASCEND_HOME_PATH`, `ASCEND_TOOLKIT_HOME`, or the standard
`/usr/local/Ascend` locations, and writes `build/aclnn/_lobotomy_aclnn.so`. Pass `--check` to
print the resolved compiler command, or set `LOBOTOMY_ACLNN_LIBRARY` at runtime to load an
extension from another location.

C++ sources live in `libs/modeling/csrc/aclnn`. `aclnn_common.h` holds the tensor descriptor,
scalar, workspace, stream, and status helpers; `aclnn_add.cpp` is a minimal float32 add
example used to validate the build and launch path; `bindings.cpp` exposes it through
`lobotomy.modeling.kernels.npu.aclnn`. The extension is not shipped in wheels because
CANN and torch-npu binaries are version and architecture specific.

To add an ACLNN kernel, put its C++ implementation under `libs/modeling/csrc/aclnn`, use
the helpers in `aclnn_common.h`, declare it in `aclnn_ops.h`, bind it in `bindings.cpp`,
and rebuild with `python tools/build_aclnn.py`. The build script compiles every `*.cpp`
file in that directory into the single extension module.

### Ascend C device kernels (`csrc/ascendc`)

Ascend C sources use the `.asc` extension and are compiled by `bisheng` on the Ascend
host. They can define `__global__ __aicore__` kernels and expose plain C launch wrappers
using the triple-chevron launch ABI. Build them with:

```bash
python tools/build_ascendc.py
```

The script discovers CANN and `bisheng` through the environment or standard
`/usr/local/Ascend` locations, detects the target architecture (`dav-2201` for 910B/910C,
`dav-3510` for 950) or accepts `--arch`, and writes
`build/ascendc/_lobotomy_ascendc.so`. The Python loader in
`lobotomy.modeling.kernels.npu.ascendc` loads it with `ctypes`; set
`LOBOTOMY_ASCENDC_LIBRARY` to load a different build.

Sources live in `libs/modeling/csrc/ascendc`. `add.asc` is a minimal non-tiled
Ascend C vector add kernel (for 32-byte-aligned inputs that fit in UB) plus its
`launch_ascendc_add` host entry point, used to validate compilation, device
launch, and the current NPU stream. `eigh_fused.asc` implements the full blocked
Jacobi eigendecomposition as one MIX kernel (`ascendc_eigh_fused`): AIV cores solve the
32x32 block-pair tiles and AIC cores orthonormalize and apply the rotations, with full
MIX barriers between the AIV and AIC phases. `ihc_fused.asc` implements the fully fused
identity hyperconnection read forward and backward MIX kernels, combining full-state
RMS normalization, the gate projection, gate evaluation, stream read, and their
backward passes across AIV and AIC cores. In forward stage 1, AIV computes reciprocal
RMS with overlapped input prefetch while AIC runs the gate projection; after a
full MIX barrier completes the projection, stage 2 evaluates gates and stream
math in row blocks (accumulating the four streams with `Axpy` in FP32) while
prefetching the next input chunk to overlap DMA with vector math. In backward
stage 1 at `D == 768`, stream dot products use a strided `Add` fold and one
`WholeReduceSum` without an intermediate BF16 round-trip. The backward
kernel runs AIV and AIC stages separated by full MIX barriers, tiling the
weight-gradient GEMM (and FP32 projection GEMM) to the width and dtype.
`rms_norm.asc` provides fused BF16 RMSNorm forward and backward kernels with
on-device deterministic weight-gradient reduction.
`stream_update.asc` provides a fused BF16 4-stream update backward kernel that
evenly partitions 16-row blocks across cores, batches `gate`/`d_gate` DMA in
128-row segments with continuous `dy`/`output`/`d_output` double-buffering,
and reads `dy` and `output` once instead of splitting the two reductions across
two DVM kernels.
`relu2.asc` provides fused squared-ReLU forward and backward elementwise kernels for
the ungated ReLU^2 MLP. The Python wrapper
`lobotomy.modeling.kernels.npu.ascendc.make_ascendc_eigh_fused_solver` prepares the
rotation schedule tables, orthonormalization constants, and launch closure once per
call. Add new kernels as `.asc` files in the same directory and expose a unique
`extern "C"` launch function; the build script compiles every `*.asc` file into the
shared library.

Ascend C launch wrappers invoked through `ctypes` must fetch the current stream after
flushing pending torch-npu task-queue work (the loader's `_current_stream_ptr` helper does
this). Triton and PyTorch launches are queued asynchronously by torch-npu, so a raw
`aclrtLaunchKernel` issued before the queue drains can execute out of order with the
preceding Triton kernel.

The compiled library is not shipped in wheels because it is architecture and
CANN-version specific.

## CUDA kernels (`lobotomy.modeling.kernels.cuda`)

### Fused identity-HC read path (`hyper_mix.py`)

`identity_mix` fuses full-state RMS normalization, the combined read/write
projection, the read gate, the write gate, and the identity stream read into a
single Triton forward kernel. Its backward kernel fuses the projection
weight-gradient input, RMS backward, read/write gate gradients, and the identity
stream gradient.

- `HyperConnection` dispatches to `identity_mix` for the native-BF16
  `identity_hc` preset, including inside `torch.compile` regions.
- Saved tensors: raw residual, projection weights, gate projections, and one
  FP32 inverse RMS per token. The gate projection weight gradient still uses one
  BF16 GEMM.
- Backward optimizations:
  1. **Folded residual gradient**: `identity_mix` returns a zero-copy alias of
     the residual, and `HyperConnection.update` passes it back so autograd does
     not add the two gradients in a separate pass (applies only when `update`
     receives the exact tensor passed to `read`).
  2. **No normalized-residual temporary**: backward scales the projection
     gradient by the per-row reciprocal RMS instead of materializing the
     normalized residual, using `x . (W^T dp) = (W x) . dp / inv_rms` for the
     RMS backward dot product.
  3. **Single stream read**: backward loads each stream once into registers.

Benchmarks are run with `libs/modeling/benchmarks/hyper_mix.py`. On an RTX PRO
6000 Blackwell (`d_model=448`, `n_heads=16`, `n_kv_heads=2`, `head_dim=64`,
`hidden_size=1120`, `virtual_expansion=2`, `float8-native`, compiled,
`batch_size=64`, `sequence_length=2048`, `accumulation_steps=4`), `identity_mix`
reduced median step time by 7.0% (2587 ms to 2406 ms) and peak memory by 5.8%
(67.84 GiB to 63.91 GiB). On an A40 (native BF16, width 1024, 4 streams,
`16x2048`), the backward optimizations reduced HC read+update branch time from
9.20 ms to 7.51 ms and branch peak allocation from 1.32 GiB to 1.07 GiB.

`test_identity_mix` checks forward outputs and first-order gradients against a
PyTorch reference (relative RMS difference ~5e-7 in FP32, 0.35-0.5% in BF16).

### Attention residuals (`attention_residual.py`)

Fused Triton kernels adapted from FLA (`fla/ops/attnres/fused.py`) for Block
and Full AttnRes, preserving the residual rounding boundary before output
RMSNorm. Used when `model.attention_residual.backend=fla`.

### Dynamic 1D convolutions (`dynamic_conv1d/`)

Headwise (`headwise.py`) and low-rank (`lowrank.py`) Triton kernels for
short dynamic convolutions on Q, K, and V (adapted from
`OliverSieberling/dynamic-conv1d`). Used on CUDA for standard sequences; packed
documents use a boundary-aware PyTorch path.

### Patch cross-entropy (`patch_loss.py`)

`patch_cross_entropy_kernel` fuses cross-entropy, optional z-loss, and in-place
logit gradient computation for shared-distribution patch targets during patch
pretraining when `model.lm_head.loss_implementation=fused_linear`.
