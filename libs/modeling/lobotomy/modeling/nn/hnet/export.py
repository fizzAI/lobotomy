import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from lobotomy.modeling import byte_tokenizer


def export_hnet(model, output_path, tokenizer_config, *, max_sequence_length=32768):
    from .configuration_hnet import HNetHFConfig

    if tokenizer_config.backend != "bytes":
        raise ValueError("H-Net standalone export currently requires byte tokenization")
    if model.vocab_size != tokenizer_config.vocab_size:
        raise ValueError("H-Net export requires the logical byte vocabulary size")
    root = Path(output_path)
    root.mkdir(parents=True, exist_ok=True)
    config = HNetHFConfig(
        hnet=model.config.core_config(),
        special_tokens=tokenizer_config.special_tokens,
        max_position_embeddings=max_sequence_length,
        dtype=str(model.dtype).removeprefix("torch."),
    )
    config.architectures = ["HNetForCausalLM"]
    config.auto_map = {
        "AutoConfig": "configuration_hnet.HNetHFConfig",
        "AutoModel": "modeling_hnet.HNetForCausalLM",
        "AutoModelForCausalLM": "modeling_hnet.HNetForCausalLM",
    }
    config.save_pretrained(root)
    state = {
        "model." + name: value.detach().cpu().contiguous()
        for name, value in model.state_dict().items()
    }
    if model.config.tie_word_embeddings:
        state.pop("model.lm_head.weight")
    save_file(state, str(root / "model.safetensors"), metadata={"format": "pt"})
    source = Path(__file__).parent
    for name in ("configuration_hnet.py", "modeling_hnet.py", "core.py"):
        text = (
            (source / name)
            .read_text()
            .replace(
                "from lobotomy.modeling.byte_tokenizer import ByteTokenizer",
                "from .byte_tokenizer import ByteTokenizer",
            )
        )
        (root / name).write_text(text)
    save_byte_tokenizer(tokenizer_config, root, max_sequence_length=max_sequence_length)
    (root / "generation_config.json").write_text(
        json.dumps(
            {
                "bos_token_id": 258,
                "eos_token_id": 256,
                "pad_token_id": 257,
                "use_cache": True,
                "suppress_tokens": [257, 258],
            }
        )
    )


def save_byte_tokenizer(tokenizer_config, output_path, *, max_sequence_length=32768):
    from .tokenization_hnet import HNetByteTokenizer

    root = Path(output_path)
    root.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).parent
    text = (
        (source / "tokenization_hnet.py")
        .read_text()
        .replace(
            "from lobotomy.modeling.byte_tokenizer import ByteTokenizer",
            "from .byte_tokenizer import ByteTokenizer",
        )
    )
    (root / "tokenization_hnet.py").write_text(text)
    (root / "byte_tokenizer.py").write_text(Path(byte_tokenizer.__file__).read_text())
    tokenizer = HNetByteTokenizer(
        special_tokens=tokenizer_config.special_tokens, model_max_length=max_sequence_length
    )
    tokenizer.save_pretrained(root)
    path = root / "tokenizer_config.json"
    data = json.loads(path.read_text())
    data["auto_map"] = {"AutoTokenizer": ["tokenization_hnet.HNetByteTokenizer", None]}
    path.write_text(json.dumps(data, indent=2))
    return tokenizer


def convert_hnet_checkpoint(
    checkpoint_path,
    output_path,
    config_dict,
    tokenizer_dict,
    *,
    model_state_dict=None,
    dtype=None,
    max_sequence_length=None,
    validate=True,
    **kwargs,
):
    from lobotomy.modeling.distributed.checkpoint import load_model_and_optim_state
    from lobotomy.modeling.tokenizer import TokenizerConfig
    from .config import HNetConfig

    config = HNetConfig.from_dict(config_dict)
    if dtype is not None:
        config.dtype = dtype
    model = config.build()
    if model_state_dict is None:
        path = str(checkpoint_path).rstrip("/")
        if not path.endswith("/model_and_optim"):
            path += "/model_and_optim"
        load_model_and_optim_state(path, model)
    else:
        model.load_state_dict(model_state_dict, strict=True)
    model.eval()
    export_hnet(
        model,
        output_path,
        TokenizerConfig.from_dict(tokenizer_dict),
        max_sequence_length=max_sequence_length or 32768,
    )
    if validate:
        from transformers import AutoModelForCausalLM

        exported = AutoModelForCausalLM.from_pretrained(output_path, trust_remote_code=True).eval()
        ids = torch.tensor([[258, 72, 195, 169, 108, 108, 111]])
        with torch.no_grad():
            torch.testing.assert_close(
                model(ids).float(),
                exported(ids, use_cache=False).logits.float(),
                atol=2e-3 if model.dtype != torch.float32 else 1e-5,
                rtol=2e-3 if model.dtype != torch.float32 else 1e-5,
            )
