import os

import torch

from lobotomy.modeling.nn.attention import AttentionBackendName
from lobotomy.modeling.nn.transformer import TransformerConfig
from lobotomy.modeling.nn.transformer.parallel import parallelize_model
from lobotomy.modeling.testing import requires_npu
from lobotomy.runtime.dtypes import DType


@requires_npu
def test_npu_compiled_model_trains_on_packed_documents(monkeypatch, tmp_path):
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
        attn_backend=AttentionBackendName.npu_fusion,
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
