from copy import deepcopy

import pytest
import torch

from lobotomy.experiments.nn.hnet import HNetConfig, HNetStageConfig
from lobotomy.experiments.nn.hnet.core import Mamba2, Stage
from lobotomy.modeling.tokenizer import TokenizerConfig


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def tiny_model(stages=2):
    mixer = {"kind": "mamba2", "state_size": 4, "head_dim": 8, "backend": "torch"}
    config = HNetConfig(
        stages=[
            HNetStageConfig(16, 2.0, encoder=[dict(mixer)], decoder=[dict(mixer)])
            for _ in range(stages)
        ],
        backbone_width=16,
        backbone=[{"kind": "attention", "n_heads": 2, "window": 3}],
    )
    model = config.build()
    model.init_weights()
    return model


def test_causal_cached_partitioned_and_padding():
    model = tiny_model().eval()
    ids = torch.tensor([[258, 7, 8, 4, 9, 3], [257, 257, 258, 2, 6, 1]])
    mask = ids != 257
    with torch.no_grad():
        full = model(ids, attention_mask=mask)
        altered = ids.clone()
        altered[:, 4:] = 32
        torch.testing.assert_close(full[:, :4], model(altered, attention_mask=mask)[:, :4])
        state, pieces = None, []
        for start, end in [(0, 2), (2, 3), (3, 6)]:
            logits, _, state, _ = model.forward_core(
                ids[:, start:end], mask[:, start:end], cache=state, use_cache=True
            )
            pieces.append(logits)
        torch.testing.assert_close(full, torch.cat(pieces, 1), atol=1e-6, rtol=1e-5)
        for row in range(2):
            single = model(ids[row : row + 1, mask[row]])
            torch.testing.assert_close(full[row, mask[row]], single[0], atol=1e-6, rtol=1e-5)


def test_packed_documents_reset_every_stage():
    model = tiny_model().eval()
    ids = torch.tensor([[258, 11, 12, 258, 13, 14]])
    with torch.no_grad():
        packed = model(ids, cu_doc_lens=torch.tensor([0, 3, 6]))
        independent = torch.cat((model(ids[:, :3]), model(ids[:, 3:])), 1)
    torch.testing.assert_close(packed, independent)


def test_prediction_loss_trains_router_and_small_corpus():
    model = tiny_model(1)
    ids = torch.tensor([[258, 65, 66, 65, 66, 65, 66]])
    labels = torch.tensor([[65, 66, 65, 66, 65, 66, 256]])
    initial = model(ids, labels=labels).ce_loss.detach()
    model(ids, labels=labels).ce_loss.backward()
    assert model.hierarchy.router.weight.grad.norm() > 0
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.008)
    for _ in range(16):
        optimizer.zero_grad()
        loss = model(ids, labels=labels).loss
        loss.backward()
        optimizer.step()
    assert model(ids, labels=labels).ce_loss < initial * 0.7


def test_microbatch_objective_and_resume():
    model = tiny_model(1)
    other = deepcopy(model)
    ids = torch.tensor([[258, 5, 6], [258, 9, 1]])
    labels = torch.tensor([[5, 6, 256], [9, 1, -100]])
    denominator = (labels != -100).sum()
    model(ids, labels=labels, loss_reduction="sum", loss_div_factor=denominator).loss.backward()
    for i in range(2):
        other(
            ids[i : i + 1],
            labels=labels[i : i + 1],
            loss_reduction="sum",
            loss_div_factor=denominator,
        ).loss.backward()
    for p, q in zip(model.parameters(), other.parameters(), strict=False):
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, atol=1e-5, rtol=1e-4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    optimizer.step()
    resumed = tiny_model(1)
    resumed.load_state_dict(deepcopy(model.state_dict()))
    restored_optim = torch.optim.AdamW(resumed.parameters(), lr=0.001)
    restored_optim.load_state_dict(deepcopy(optimizer.state_dict()))
    for m, optim in [(model, optimizer), (resumed, restored_optim)]:
        optim.zero_grad()
        m(ids, labels=labels).loss.backward()
        optim.step()
    for p, q in zip(model.parameters(), resumed.parameters(), strict=False):
        torch.testing.assert_close(p, q)


def test_single_position_and_no_inner_updates():
    model = tiny_model().eval()
    for module in model.modules():
        if isinstance(module, Stage):
            module.router.weight.data.zero_()
            module.router.bias.data.fill_(-10)
    ids = torch.tensor([[258, 4, 5]])
    with torch.no_grad():
        logits, _, cache, _ = model.forward_core(ids[:, :1], use_cache=True)
        inner = deepcopy(cache[0]["inner"])
        tail, _, cache, _ = model.forward_core(ids[:, 1:], cache=cache, use_cache=True)
        torch.testing.assert_close(torch.cat((logits, tail), 1), model(ids))
        torch.testing.assert_close(cache[0]["inner"]["last"], inner["last"])


def test_export_native_and_hf_generation(tmp_path):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from lobotomy.experiments.generate.hnet_generation_module import HNetGenerationModule
    from lobotomy.experiments.nn.hnet.export import export_hnet

    model = tiny_model().eval()
    export_hnet(model, tmp_path, TokenizerConfig.bytes())
    exported = AutoModelForCausalLM.from_pretrained(tmp_path, trust_remote_code=True).eval()
    tokenizer = AutoTokenizer.from_pretrained(tmp_path, trust_remote_code=True)
    assert tokenizer.encode("hé <|eos|>") == list("hé <|eos|>".encode())
    ids = torch.tensor([[258, 65, 66]])
    with torch.no_grad():
        torch.testing.assert_close(exported(ids, use_cache=False).logits, model(ids))
        actual = exported.generate(ids, max_new_tokens=4, do_sample=False)
        expected, _, _ = HNetGenerationModule(model).generate_batch(
            ids, max_new_tokens=4, do_sample=False
        )
    assert torch.equal(actual, expected)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for FLA parity")
def test_fla_mamba_forward_backward_and_cache():
    pytest.importorskip("fla")
    torch.manual_seed(42)
    reference = Mamba2(64, head_dim=32, state_size=32, backend="torch").cuda().bfloat16()
    accelerated = deepcopy(reference)
    accelerated.backend = "fla"
    x = torch.randn(2, 19, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    expected, expected_state = reference(x, use_cache=True)
    actual, actual_state = accelerated(y, use_cache=True)
    torch.testing.assert_close(actual, expected, atol=0.04, rtol=0.04)
    torch.testing.assert_close(actual_state["ssm"], expected_state["ssm"], atol=0.04, rtol=0.04)
    expected.float().square().mean().backward()
    actual.float().square().mean().backward()
    torch.testing.assert_close(x.grad, y.grad, atol=0.002, rtol=0.05)
    next_x = torch.randn(2, 1, 64, device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(
        accelerated(next_x, actual_state, True)[0],
        reference(next_x, expected_state, True)[0],
        atol=0.04,
        rtol=0.04,
    )


def test_hnet_declares_the_strategies_it_rejects():
    """The trainer reads these flags instead of importing this package."""
    from lobotomy.experiments.nn.hnet import HNet

    for capability in (
        "tensor_parallel",
        "context_parallel",
        "expert_parallel",
        "pipeline_parallel",
        "float8",
        "patch_training",
    ):
        assert getattr(HNet, f"supports_{capability}") is False
    assert HNet.supports_matrix_optim is True
