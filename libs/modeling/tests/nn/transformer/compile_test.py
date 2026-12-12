import os
from unittest.mock import Mock, patch

import pytest
import torch

from lobotomy.modeling.nn.attention import AttentionBackendName
from lobotomy.modeling.nn.hyper_connection import HyperConnectionConfig
from lobotomy.modeling.nn.transformer import TransformerConfig
from lobotomy.modeling.nn.transformer.parallel import parallelize_model
from lobotomy.modeling.testing import requires_npu
from lobotomy.runtime.dtypes import DType


@pytest.mark.parametrize(
    ("device", "hyper", "autograd", "expected"),
    [
        ("npu", True, False, False),
        ("npu", False, False, "ddp_optimizer"),
        ("cuda", True, False, "ddp_optimizer"),
        ("npu", True, True, "python_reducer_without_compiled_forward"),
    ],
)
def test_ddp_compilation_preserves_ascend_hyperconnection_blocks(device, hyper, autograd, expected):
    config = TransformerConfig.llama_like(
        d_model=64,
        vocab_size=64,
        n_layers=1,
        n_heads=4,
        dtype=DType.bfloat16,
        hyper_connection=HyperConnectionConfig.preset("identity_hc") if hyper else None,
    )
    model = config.build(init_device="meta")
    with (
        patch("torch.distributed._composable.replicate.replicate"),
        torch._dynamo.config.patch(optimize_ddp=True),
    ):
        model.apply_ddp(
            dp_mesh=Mock(device_type=device),
            compile_enabled=True,
            autograd_compile_enabled=autograd,
        )
        assert torch._dynamo.config.optimize_ddp == expected


@requires_npu
@pytest.mark.parametrize(
    "backend",
    [
        AttentionBackendName.npu_fusion,
        AttentionBackendName.flash_npu,
        AttentionBackendName.flash_npu_3,
    ],
)
def test_npu_compiled_model_trains_on_packed_documents(monkeypatch, tmp_path, backend):
    if backend == AttentionBackendName.flash_npu:
        pytest.importorskip("flash_attn_npu", exc_type=ImportError)
    elif backend == AttentionBackendName.flash_npu_3:
        pytest.importorskip("flash_attn_npu_3", exc_type=ImportError)
    for key in ("TORCHINDUCTOR_NPU_BACKEND", "TORCHNPU_PRECOMPILE_THREADS"):
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key)
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))

    device = torch.device("npu")
    config = TransformerConfig.llama_like(
        d_model=64,
        vocab_size=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        hidden_size_multiple_of=32,
        dtype=DType.bfloat16,
        attn_backend=backend,
    )
    eager = parallelize_model(config.build(init_device="meta"), world_mesh=None, device=device)
    assert "TORCHINDUCTOR_NPU_BACKEND" not in os.environ

    compiled = parallelize_model(
        config.build(init_device="meta"), world_mesh=None, device=device, compile_model=True
    )
    compiled.load_state_dict(eager.state_dict())
    assert compiled.compile_enabled
    assert os.environ["TORCHINDUCTOR_NPU_BACKEND"] == "dvm"
    assert os.environ["TORCHNPU_PRECOMPILE_THREADS"] == "1"

    input_ids = torch.arange(64, device=device).view(2, 32)
    kwargs = {
        "labels": input_ids.roll(-1, dims=-1),
        "doc_lens": torch.tensor([[13, 19], [17, 15]], dtype=torch.int32),
        "max_doc_lens": [19, 17],
        "return_logits": False,
    }
    expected = eager(input_ids, **kwargs).loss
    actual = compiled(input_ids, **kwargs).loss
    expected.backward()
    actual.backward()

    torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-3)
    for param, ref in zip(compiled.parameters(), eager.parameters(), strict=True):
        assert ref.grad is not None
        torch.testing.assert_close(param.grad, ref.grad, atol=2e-3, rtol=2e-2)
