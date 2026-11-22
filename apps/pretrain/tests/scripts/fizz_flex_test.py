"""Fizz configuration checks for the FlexAttention backends.

The forward/gradient checks for those backends live with the modeling code in
``libs/modeling/tests/nn/attention/flex_test.py``; what remains here is the recipe
resolution that only the pretraining app owns.
"""

import pytest

from lobotomy.modeling.nn.attention import AttentionBackendName
from lobotomy.pretrain.cli import get_parser
from lobotomy.pretrain.config import build_config


@pytest.mark.parametrize("custom_mtp", [False, True])
@pytest.mark.parametrize("backend_name", ["flex", "flex_flash"])
def test_fizz_flex_config(custom_mtp, backend_name):
    args = get_parser().parse_args(
        [
            "--dry-run",
            "--trainer.save_folder=/tmp/fizz-flex",
            "--recipe.eval.ppl=false",
            f"--model.block.sequence_mixer.backend={backend_name}",
            "--model.block.sequence_mixer.use_attention_sink=true",
            "--model.mtp.num_layers=1",
            *([f"--model.mtp.block.sequence_mixer.backend={backend_name}"] if custom_mtp else []),
        ]
    )
    config = build_config(args)
    assert config.model.block.sequence_mixer.backend == AttentionBackendName(backend_name)
    assert config.model.block.sequence_mixer.use_attention_sink
    if custom_mtp:
        assert config.model.mtp.block.sequence_mixer.backend == AttentionBackendName(backend_name)


def test_fizz_flex_flash_rejects_fp32():
    args = get_parser().parse_args(
        [
            "--trainer.save_folder=/tmp/fizz-flex-flash",
            "--recipe.eval.ppl=false",
            "--recipe.precision=fp32",
            "--model.block.sequence_mixer.backend=flex_flash",
        ]
    )
    with pytest.raises(ValueError, match="FP32 computation requires the torch or flex"):
        build_config(args)
