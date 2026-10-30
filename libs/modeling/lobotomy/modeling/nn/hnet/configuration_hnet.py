from transformers import PretrainedConfig


class HNetHFConfig(PretrainedConfig):
    model_type = "lobotomy_hnet"

    def __init__(self, hnet=None, special_tokens=None, max_position_embeddings=32768, **kwargs):
        kwargs.setdefault("pad_token_id", 257)
        kwargs.setdefault("eos_token_id", 256)
        kwargs.setdefault("bos_token_id", 258)
        kwargs.setdefault(
            "tie_word_embeddings", True if hnet is None else hnet.get("tie_word_embeddings", True)
        )
        super().__init__(**kwargs)
        self.hnet = hnet
        self.special_tokens = special_tokens or {}
        self.vocab_size = 259 if hnet is None else hnet["vocab_size"]
        self.max_position_embeddings = max_position_embeddings
        self.use_cache = True
        self.is_decoder = True
