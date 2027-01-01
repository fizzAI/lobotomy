"""Configuration for the standalone Hugging Face Rambley v2 models."""

from copy import deepcopy

from transformers import AutoConfig, PretrainedConfig


class RambleyV2Config(PretrainedConfig):
    """Dense pre-norm transformer with per-layer overrides, depth attention, and MTP.

    The usual transformer fields define the default block. ``block_configs`` may
    supply a complete configuration for every layer, including heterogeneous
    attention heads, positional encodings, gates, sinks, and sliding windows.
    ``mtp_configs`` describe auxiliary blocks retained in causal LM checkpoints.
    ``num_prelude_blocks``, ``num_loop_blocks``, and ``num_coda_blocks`` partition
    ``block_configs`` into a prelude, a looped body, and a coda; the body runs
    ``default_loop_count`` times.
    """

    model_type = "rambley_v2"

    def __init__(
        self,
        vocab_size=16384,
        hidden_size=192,
        num_hidden_layers=8,
        num_attention_heads=6,
        num_key_value_heads=2,
        head_dim=None,
        intermediate_size=1280,
        rope_theta=10000.0,
        rope_scaling=None,
        hope_training_sequence_length=None,
        block_configs=None,
        attention_residual_eps=None,
        gated_residual=None,
        residual_dtype=None,
        mtp_configs=None,
        embed_scale=None,
        max_position_embeddings=2048,
        rms_norm_eps=1e-6,
        initializer_range=0.02,
        use_cache=True,
        num_prelude_blocks=0,
        num_loop_blocks=None,
        num_coda_blocks=0,
        default_loop_count=1,
        **kwargs,
    ):
        if (
            min(
                vocab_size, hidden_size, num_hidden_layers, num_attention_heads, num_key_value_heads
            )
            <= 0
        ):
            raise ValueError("Model dimensions and attention head counts must be positive")
        for name, value in (
            ("num_prelude_blocks", num_prelude_blocks),
            ("num_coda_blocks", num_coda_blocks),
            ("default_loop_count", default_loop_count),
        ):
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if default_loop_count < 1:
            raise ValueError("default_loop_count must be a positive integer")
        if num_loop_blocks is None:
            num_loop_blocks = num_hidden_layers - num_prelude_blocks - num_coda_blocks
        if type(num_loop_blocks) is not int or num_loop_blocks < 1:
            raise ValueError("num_loop_blocks must be a positive integer")
        if num_prelude_blocks + num_loop_blocks + num_coda_blocks != num_hidden_layers:
            raise ValueError(
                "num_prelude_blocks + num_loop_blocks + num_coda_blocks must equal "
                "num_hidden_layers"
            )
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_prelude_blocks = num_prelude_blocks
        self.num_loop_blocks = num_loop_blocks
        self.num_coda_blocks = num_coda_blocks
        self.default_loop_count = default_loop_count
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim if head_dim is not None else hidden_size // num_attention_heads
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.rope_scaling = deepcopy(rope_scaling)
        self.hope_training_sequence_length = hope_training_sequence_length
        self.gated_residual = deepcopy(gated_residual)
        self.residual_dtype = residual_dtype
        if gated_residual is not None:
            if attention_residual_eps is not None or mtp_configs:
                raise ValueError(
                    "Gated residuals cannot be combined with attention residuals or MTP"
                )
            if gated_residual.get("preset", "gated_residual") not in (
                "gated_residual",
                "identity_hc",
            ):
                raise ValueError("Unsupported hyperconnection preset")
            names = (
                ("num_streams", "rank")
                if gated_residual.get("preset", "gated_residual") == "gated_residual"
                else ("num_streams",)
            )
            for name in names:
                value = gated_residual.get(name)
                if type(value) is not int or value < 1:
                    raise ValueError(f"gated residual {name} must be a positive integer")
            if not 0 < gated_residual.get("eps", 0) < float("inf"):
                raise ValueError("gated residual eps must be finite and positive")
        if residual_dtype not in (None, "float32", "bfloat16", "float16"):
            raise ValueError("Unsupported residual dtype")
        self.attention_residual_eps = attention_residual_eps
        self.mtp_configs = deepcopy(mtp_configs) if mtp_configs is not None else []
        self.embed_scale = embed_scale
        self.rms_norm_eps = rms_norm_eps
        self.initializer_range = initializer_range
        self.use_cache = use_cache
        default_block = {
            "n_heads": num_attention_heads,
            "n_kv_heads": num_key_value_heads,
            "head_dim": self.head_dim,
            "hidden_size": intermediate_size,
            "eps": rms_norm_eps,
            "qk_norm": True,
            "use_head_qk_norm": False,
            "swiglu_limit": None,
            "film": None,
            "gated": True,
            "activation": "silu",
            "use_attention_sink": False,
            "clip_qkv": None,
            "gate": None,
            "gate_activation": None,
            "gate_full_precision": False,
            "rope_theta": rope_theta,
            "rope_scaling": rope_scaling,
            "hope_length": hope_training_sequence_length,
            "window": -1,
            "softmax_scale": None,
            "starts_block": [False, False],
            "alphas": [1.0, 1.0],
        }
        self.block_configs = deepcopy(
            block_configs
            if block_configs is not None
            else [deepcopy(default_block) for _ in range(num_hidden_layers)]
        )
        if len(self.block_configs) != num_hidden_layers:
            raise ValueError("block_configs must contain one configuration per layer")
        for cfg in [*self.block_configs, *(mtp["block"] for mtp in self.mtp_configs)]:
            if cfg["n_heads"] <= 0 or cfg["n_kv_heads"] <= 0:
                raise ValueError("Attention head counts must be positive")
            if cfg["n_heads"] % cfg["n_kv_heads"]:
                raise ValueError("n_heads must be divisible by n_kv_heads")
            activation = cfg.get("activation", "silu")
            if activation not in ("silu", "relu2"):
                raise ValueError(f"Unsupported MLP activation: {activation}")
            gated = cfg.get("gated", True)
            if type(gated) is not bool:
                raise ValueError("MLP gated must be a boolean")
            limit = cfg.get("swiglu_limit")
            if limit is not None:
                if not gated:
                    raise ValueError("swiglu_limit requires a gated MLP")
                if activation != "silu":
                    raise ValueError("swiglu_limit requires the silu activation")
                if not isinstance(limit, (int, float)) or not 0 < limit < float("inf"):
                    raise ValueError("swiglu_limit must be finite and positive")
            film = cfg.get("film")
            if film is not None:
                if not isinstance(film, dict) or set(film) != {"rank", "n"}:
                    raise ValueError("film must be None or a mapping with rank and n")
                film_rank = film["rank"]
                if film_rank is not None and (type(film_rank) is not int or film_rank < 1):
                    raise ValueError("film rank must be a positive integer or None")
                film_n = film["n"]
                if type(film_n) is not int or film_n < 1:
                    raise ValueError("film n must be a positive integer")
            if cfg.get("gate") is not None and cfg.get("gate_activation") not in (
                "sigmoid",
                "silu",
            ):
                raise ValueError("Unsupported attention gate activation")
            expansion = cfg.get("virtual_expansion")
            rank = cfg.get("postmix_rank")
            if expansion is not None and (
                type(expansion) is not int or expansion < 1 or cfg["n_heads"] % expansion
            ):
                raise ValueError("virtual_expansion must be a positive divisor of n_heads")
            if rank is not None and (type(rank) is not int or rank < 1):
                raise ValueError("postmix_rank must be a positive integer")
            if cfg["head_dim"] <= 0 or (cfg["rope_theta"] is not None and cfg["head_dim"] % 2):
                raise ValueError("Rotary attention requires a positive, even head_dim")
            if cfg.get("hope_length") is not None and cfg["hope_length"] <= 0:
                raise ValueError("hope_length must be positive")
            if cfg["window"] < -1:
                raise ValueError("window must be -1 (full attention) or non-negative")
            if cfg.get("reordered_norm", False):
                raise ValueError("rambley_v2 requires default pre-norm blocks")
            if cfg.get("post_norm", False) and (
                gated_residual is not None or attention_residual_eps is not None
            ):
                raise ValueError("Post-norm blocks cannot use gated or attention residuals")
        # Transformers validates serialized rope_parameters during its initializer,
        # so all dimensions used by that validation must already be available.
        super().__init__(**kwargs)
        # Both auto classes load from the same portable modeling file. Keep these
        # entries even when only the causal LM is saved with save_pretrained().
        self.auto_map = {
            "AutoConfig": "config_rambley_v2.RambleyV2Config",
            "AutoModel": "modeling_rambley_v2.RambleyV2Model",
            "AutoModelForCausalLM": "modeling_rambley_v2.RambleyV2ForCausalLM",
        }

    @property
    def unrolled_num_layers(self):
        """Number of layer executions per forward after unrolling the loop body."""
        return (
            self.num_prelude_blocks
            + self.num_loop_blocks * self.default_loop_count
            + self.num_coda_blocks
        )


AutoConfig.register(RambleyV2Config.model_type, RambleyV2Config, exist_ok=True)
RambleyV2Config.register_for_auto_class("AutoConfig")
