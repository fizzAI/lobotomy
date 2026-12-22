"""Compare optimizer variants to references."""

import pytest
import torch

from lobotomy.optimizer import Lion, Muon, SkipStepLion, SkipStepMuon


@pytest.mark.parametrize(
    "regular_type,skip_type,shape,kwargs",
    [
        (Lion, SkipStepLion, (4,), {"lr": 1e-4}),
        (
            Muon,
            SkipStepMuon,
            (2, 3),
            {"lr": 0.02, "adjust_lr": None, "weight_decay": 0.1},
        ),
    ],
)
def test_skip_variant_matches_regular_when_no_spikes(
    regular_type, skip_type, shape, kwargs
) -> None:
    torch.manual_seed(42)
    initial = torch.randn(shape)
    regular_parameter = torch.nn.Parameter(initial.clone())
    skip_parameter = torch.nn.Parameter(initial.clone())
    regular = regular_type([regular_parameter], **kwargs)
    skip = skip_type([skip_parameter], **kwargs)

    for _ in range(5):
        gradient = torch.randn_like(initial)
        regular_parameter.grad = gradient.clone()
        skip_parameter.grad = gradient.clone()
        skip.latest_loss = 1.0
        skip.latest_grad_norm = 1.0
        regular.step()
        skip.step()
        assert skip.step_skipped.item() == 0.0
        torch.testing.assert_close(skip_parameter, regular_parameter)
