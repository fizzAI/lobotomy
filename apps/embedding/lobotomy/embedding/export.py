import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from lobotomy.cli.export_utils import staged_output
from lobotomy.embedding.train import checkpoint_config
from lobotomy.modeling.distributed.checkpoint import load_experiment_config_from_checkpoint
from lobotomy.modeling.nn.hf.convert_checkpoint import convert_checkpoint_to_hf
from lobotomy.modeling.tokenizer import TokenizerConfig
from lobotomy.runtime.environment import prepare_cli_environment


def prepare_tokenizer(path, tokenizer_config, max_length):
    from tokenizers.processors import TemplateProcessing
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    tokenizer.padding_side = "right"
    tokenizer.truncation_side = "right"
    tokenizer.model_max_length = max_length
    if tokenizer.pad_token_id != tokenizer_config.pad_token_id:
        tokenizer.pad_token = tokenizer.convert_ids_to_tokens(tokenizer_config.pad_token_id)
    if tokenizer.eos_token_id != tokenizer_config.eos_token_id:
        tokenizer.eos_token = tokenizer.convert_ids_to_tokens(tokenizer_config.eos_token_id)
    if (
        tokenizer.pad_token_id != tokenizer_config.pad_token_id
        or tokenizer.eos_token_id != tokenizer_config.eos_token_id
    ):
        raise ValueError("Exported tokenizer cannot represent checkpoint EOS and padding tokens")

    probes = ["", "A short example", "A longer example " * (max_length + 1)]

    def matches():
        for text in probes:
            expected = tokenizer.encode(
                text, add_special_tokens=False, truncation=True, max_length=max_length - 1
            )
            actual = tokenizer.encode(
                text, add_special_tokens=True, truncation=True, max_length=max_length
            )
            if actual != [*expected, tokenizer_config.eos_token_id]:
                return False
        return True

    if not matches():
        if not tokenizer.is_fast:
            raise ValueError(
                "Tokenizer must append EOS without other special tokens and preserve EOS "
                "when truncating; automatic conversion requires a fast tokenizer"
            )
        eos = tokenizer.convert_ids_to_tokens(tokenizer_config.eos_token_id)
        tokenizer.backend_tokenizer.post_processor = TemplateProcessing(
            single=f"$A {eos}",
            pair=f"$A {eos} $B:1 {eos}:1",
            special_tokens=[(eos, tokenizer_config.eos_token_id)],
        )
        if not matches():
            raise ValueError("Failed to configure EOS tokenization")
    tokenizer.save_pretrained(path)


def main():
    parser = argparse.ArgumentParser(
        description="Export an embedding checkpoint as a Sentence Transformer"
    )
    parser.add_argument("checkpoint", help="Native checkpoint directory or URL")
    parser.add_argument("output", help="Local output directory")
    parser.add_argument(
        "--max-length", type=int, default=512, help="Maximum tokens including EOS (default: 512)"
    )
    parser.add_argument("--tokenizer-id", help="Override checkpoint tokenizer ID or path")
    parser.add_argument("--device", help="Device used for conversion")
    parser.add_argument(
        "--no-validate",
        action="store_true",
        help="Skip native-to-Hugging Face conversion validation",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.max_length < 2:
        parser.error("--max-length must be at least 2")

    import torch
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer.modules import Normalize, Pooling, Transformer

    prepare_cli_environment()
    config = checkpoint_config(load_experiment_config_from_checkpoint(args.checkpoint))
    tokenizer_config = TokenizerConfig.from_dict(config["dataset"]["tokenizer"])
    with TemporaryDirectory() as temporary:
        hf_path = Path(temporary) / "hf"
        convert_checkpoint_to_hf(
            args.checkpoint,
            hf_path,
            config["model"],
            config["dataset"]["tokenizer"],
            tokenizer_id=args.tokenizer_id,
            max_sequence_length=args.max_length,
            validate=not args.no_validate,
            device=torch.device(args.device) if args.device else None,
        )
        if args.tokenizer_id:
            from transformers import AutoTokenizer

            AutoTokenizer.from_pretrained(
                args.tokenizer_id, trust_remote_code=True
            ).save_pretrained(hf_path)
        prepare_tokenizer(hf_path, tokenizer_config, args.max_length)
        transformer = Transformer(
            str(hf_path),
            max_seq_length=args.max_length,
            model_kwargs={"trust_remote_code": True},
            processor_kwargs={"trust_remote_code": True},
            modality_config={
                "text": {"method": "forward", "method_output_name": "last_hidden_state"}
            },
            module_output_name="token_embeddings",
        )
        pooling = Pooling(transformer.get_embedding_dimension(), pooling_mode="lasttoken")
        model = SentenceTransformer(
            modules=[transformer, pooling, Normalize()], device=args.device or "cpu"
        )
        with staged_output(Path(args.output).absolute(), args.overwrite) as output:
            model.save_pretrained(str(output), create_model_card=False)


if __name__ == "__main__":
    main()
