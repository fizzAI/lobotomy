# Installation

Lobotomy is managed as a `uv` workspace and requires Python 3.12 or newer.

For Ascend NPUs, follow the [Ascend setup](#ascend-npus) instead of running `uv sync`.

## Standard setup

From the repository root:

```bash
uv sync
```

This installs every workspace package in editable mode along with the
development dependencies.

The base installation does not include every optional backend or logging
integration. Install extras per package as needed:

```bash
uv sync --package pretrain --extra hf --extra wandb
```

| Package | Available extras |
| --- | --- |
| `cli`, `pretrain` | `eval`, `comet`, `hf`, `wandb`, `swanlab` |
| `experiments`, `rl` | `hf`, `wandb` |
| `preference` | `wandb` |
| `embedding` | `wandb`, `export` (Sentence Transformers export) |
| `modeling` | `fa4`, `fla`, `torchao`, `testing` |
| `runtime` | `ascend` |
| `train` | `testing` |

### Ascend NPUs

Start with a host that has the Ascend driver and CANN toolkit installed. Check
that `npu-smi info` lists your device. In each new shell, load the CANN environment
unless your host already does so (adjust the path for your installation):

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

Use the **CPU build of PyTorch** and a matching `torch-npu` release compatible
with your CANN version. The CUDA build can register conflicting allocator settings
and cause Python to abort when importing `torch_npu`. Use `uv pip` rather than
`uv sync` to avoid replacing the CPU build with the default build from the lockfile.

On 910B3 and 910C nodes, we've used the following versions:

- CANN 9.1.0 or 9.2.0
- `torch==2.14.0` (CPU) and `torch-npu==2.14.0`
- `triton-ascend==3.6.0.post2` (optional, for custom kernels)

From the repository root, choose **one** of these setups. If your image already
provides a compatible PyTorch and `torch-npu` pair, reuse it:

```bash
uv venv --system-site-packages
source .venv/bin/activate
```

Otherwise, install both packages in a fresh environment:

```bash
uv venv
source .venv/bin/activate
uv pip install "torch==2.14.0" --index-url https://download.pytorch.org/whl/cpu
uv pip install "torch-npu==2.14.0"
```

In either case, verify that Python can access the NPU:

```bash
python -c 'import torch, torch_npu; print(torch.npu.get_device_name(0))'
```

Install the remaining dependencies and workspace packages without re-resolving
PyTorch. Each editable package needs its own `-e` flag:

```bash
uv pip install cached-path dataclass-extensions pyyaml rich transformers safetensors \
    huggingface_hub tqdm bettermap importlib_resources requests urllib3 click packaging \
    tokenizers 'filelock<4' pytest pytest-xdist

# Optional: in-loop evaluation and W&B logging
uv pip install torchmetrics 'datasets>=5.1.0' wandb

for p in libs/utils libs/io libs/config libs/runtime libs/modeling libs/data libs/eval \
         libs/optimizer libs/train libs/cli libs/experiments apps/pretrain apps/tokenize apps/hf \
         apps/preference apps/embedding apps/rl; do
  uv pip install --no-deps -e "$p"
done
```

Run the NPU tests to check fused attention and graph replay:

```bash
python -m pytest libs/modeling/tests/nn/attention/npu_test.py -m npu
python -m pytest libs/train/tests/train_module/transformer/npu_graph_test.py -m npu
```

#### Optional: Triton kernels on Ascend

[Custom NPU kernels](kernels.md#ascend-npu-kernels-lobotomymodelingkernelsnpu)
require an Ascend build of Triton. Importing `triton` alone does not confirm NPU
support. After installing `triton-ascend`, verify the active target:

```bash
python - <<'PY'
import torch_npu
from triton.runtime import driver
from lobotomy.modeling.kernels._triton import has_npu_triton

print(driver.active.get_current_target())
assert has_npu_triton(), "Expected the Ascend Triton backend"
PY
```

Calling `driver.active.get_current_target()` directly shows initialization errors
that would otherwise cause Lobotomy to use fallback implementations.

#### Compiler errors when building Triton (`npu_utils.cpp`)

Triton compiles an `npu_utils.cpp` helper the first time it selects an NPU target,
and it needs a C++20-capable compiler. On older hosts the default GCC 9 fails:

```
g++: error: unrecognized command line option '-std=c++20'; did you mean '-std=c++2a'?
```

Switching to `-std=c++2a` does **not** fix it. GCC 9's C++ standard library predates
C++20, so it then fails on missing headers:

```
#error C++20 or later compatible compiler is required to use ATen.
fatal error: compare: No such file or directory
```

The fix is to point Triton at a newer GCC. If a newer one is installed (GCC 13
worked), create a small wrapper and set `CC` to it. The wrapper appends `-std=c++20`
so Triton's own build flags are honored:

```bash
# $HOME/cxx13
#!/bin/sh
exec /usr/bin/g++-13 "$@" -std=c++20
```

```bash
chmod +x "$HOME/cxx13"
export CC="$HOME/cxx13"
```

Point `TRITON_CACHE_DIR` and `TORCHINDUCTOR_CACHE_DIR` at fresh directories too, so
artifacts compiled with the old compiler are not reused:

```bash
export TRITON_CACHE_DIR=$HOME/cache/triton13
export TORCHINDUCTOR_CACHE_DIR=$HOME/cache/inductor13
```

After switching, re-run the Triton target check above. It should print
`GPUTarget(backend='npu', ...)` and `has_npu_triton()` should return `True`. If the
NPU tests still fall back to PyTorch, the compiler was not picked up: run
`$CC --version` to confirm it resolves to the intended binary.

#### Optional: C++/ACLNN extensions

C++ kernels that call CANN ACLNN APIs are built on the Ascend host and loaded as an
optional extension. The build needs a C++20 compiler, CANN headers and libraries, and
the same `torch` and `torch-npu` installations used at runtime. With the CANN
environment sourced:

```bash
python tools/build_aclnn.py
```

This writes `build/aclnn/_lobotomy_aclnn.so`; `python -m pytest
libs/modeling/tests/kernels/npu/aclnn_test.py -m npu` builds it if needed and validates
the launch path with a small float32 ACLNN addition example. See
[Kernels](kernels.md#cppaclnn-extensions-csrcaclnn) for the source layout and runtime
loader.

Ascend C device kernels (`.asc` sources using `kernel_operator.h`) are built separately
with `bisheng`:

```bash
python tools/build_ascendc.py
```

This writes `build/ascendc/_lobotomy_ascendc.so`;
`libs/modeling/tests/kernels/npu/ascendc_test.py -m npu` builds it if needed and
validates the device launch path. When this library is present, `blocked_jacobi_eigh` uses
its fused Ascend C MIX eigendecomposition kernel instead of the Triton implementation,
and the `identity_hc` hyperconnection read path uses the fully fused Ascend C MIX kernels
when its shape and dtype preconditions hold. See
[Kernels](kernels.md#ascend-c-device-kernels-csrcascendc) for the ABI and loader.

See [Ascend accelerators](accelerators.md#ascend-npus) for attention backends,
compilation, graph replay and performance tuning.

## Building wheels

To build wheels for all workspace packages:

```bash
uv build --all-packages --wheel
```

Each wheel contains only its own `lobotomy.<package>` files and declares its
internal dependencies in package metadata. When deploying outside the workspace,
install the required workspace wheels together (for example,
`uv pip install dist/*.whl`), because application wheels do not bundle internal
libraries. Source distributions build outside the workspace with standard
Hatchling.
