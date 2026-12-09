import logging
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import torch
import torch.distributed as dist
import torch.distributed.checkpoint.state_dict as dist_cp_sd
from torch.distributed import DeviceMesh, ProcessGroup
from torch.distributed.checkpoint.metadata import Metadata
from tqdm import tqdm

from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.io import is_url, join_path, normalize_path
from lobotomy.io.aliases import PathOrStr
from lobotomy.modeling.batch import attention_mask_to_cache_leftpad
from lobotomy.modeling.distributed.checkpoint import (
    get_checkpoint_metadata,
    load_experiment_config_from_checkpoint,
    load_state_dict,
    swap_param_keys,
)
from lobotomy.modeling.distributed.parallel import build_world_mesh, get_dp_process_group
from lobotomy.modeling.float8 import Float8Config
from lobotomy.modeling.generate.generation_module import GenerationConfig, GenerationModule
from lobotomy.modeling.generate.sampling import sample_next_token
from lobotomy.modeling.nn.attention import Attention, AttentionBackendName
from lobotomy.modeling.nn.transformer import Transformer, TransformerConfig
from lobotomy.modeling.nn.transformer.legacy import legacy_key_mapping
from lobotomy.modeling.nn.transformer.parallel import (
    TransformerDataParallelConfig,
    parallelize_model,
)
from lobotomy.modeling.tokenizer import TokenizerConfig
from lobotomy.runtime.device import get_default_device, release_memory
from lobotomy.runtime.distributed import (
    broadcast_object,
    get_fs_local_rank,
    get_rank,
    get_world_size,
    is_distributed,
)
from lobotomy.runtime.dtypes import DType
from lobotomy.runtime.logging import log_or_print
from lobotomy.runtime.tensor import move_to_device

log = logging.getLogger(__name__)


def _widen(buffer: torch.Tensor, width: int, fill: int) -> torch.Tensor:
    """Return ``buffer`` with at least ``width`` columns along the sequence dimension."""
    if width <= buffer.shape[1]:
        return buffer
    grown = buffer.new_full(
        (buffer.shape[0], max(width, 2 * buffer.shape[1]), *buffer.shape[2:]), fill
    )
    grown[:, : buffer.shape[1]] = buffer
    return grown


@dataclass
class _GenerationResult:
    """Generated tokens plus the optional per-step values a caller asked to keep."""

    generated_ids: torch.Tensor
    logits: torch.Tensor | None
    logprobs: torch.Tensor | None
    entropies: torch.Tensor | None


class TransformerGenerationModule(GenerationModule):
    """Module for autoregressive text generation with transformer models."""

    def __init__(
        self,
        model: Transformer,
        generation_config: GenerationConfig,
        compile_model: bool = False,
        float8_config: Float8Config | None = None,
        dp_config: TransformerDataParallelConfig | None = None,
        device: torch.device | None = None,
        state_dict_load_opts: dist_cp_sd.StateDictOptions | None = None,
        state_dict_save_opts: dist_cp_sd.StateDictOptions | None = None,
        load_key_mapping: dict[str, str] | None = None,
    ):
        super().__init__()

        self.device = device or get_default_device()

        self.world_mesh: DeviceMesh | None = None
        if is_distributed():
            self.world_mesh = build_world_mesh(dp=dp_config, device_type=self.device.type)
        elif dp_config is not None:
            raise OLMoConfigurationError(
                "Training parallelism configs are only valid for distributed training"
            )

        # Parallelize model.
        self.model = parallelize_model(
            model,
            world_mesh=self.world_mesh,
            device=self.device,
            compile_model=compile_model,
            float8_config=float8_config,
            dp_config=dp_config,
        )
        self._model_mode: Literal["train", "eval"] | None = None

        self._dp_config = dp_config
        self.state_dict_save_opts = state_dict_save_opts or dist_cp_sd.StateDictOptions(strict=True)
        self.state_dict_load_opts = state_dict_load_opts or dist_cp_sd.StateDictOptions(strict=True)
        self.load_key_mapping = load_key_mapping
        self._generation_config = generation_config

    @property
    def dp_process_group(self) -> dist.ProcessGroup | None:
        return None if self.world_mesh is None else get_dp_process_group(self.world_mesh)

    @property
    def world_size(self) -> int:
        return get_world_size()

    def state_dict(self) -> dict[str, Any]:
        return {
            "model": dist_cp_sd.get_model_state_dict(self.model, options=self.state_dict_save_opts),
        }

    def state_dict_to_load(self, metadata: Metadata) -> dict[str, Any]:
        state_dict = super().state_dict_to_load(metadata)
        # Ask the distributed planner for the tensor names older checkpoints use.
        swap_param_keys(
            state_dict,
            legacy_key_mapping(state_dict.get("model", {})),
            metadata=metadata,
            quiet=True,
        )
        return state_dict

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        mapping = legacy_key_mapping(name for name, _ in self.model.named_parameters())
        if mapping:
            swap_param_keys(state_dict, mapping, reverse=True, quiet=True)
        dist_cp_sd.set_model_state_dict(
            self.model, state_dict["model"], options=self.state_dict_load_opts
        )

    def prepare_inference_cache(self, batch_size: int, max_seq_len: int):
        # Note: not all models use key-value caches, which is why this method
        # is called "prepare_inference_cache" rather than "prepare_kv_cache".
        # For example, Mamba requires cache state but doesn't use a kv-cache.
        for block in self.model.blocks.values():
            assert isinstance(block.attention, Attention)
            attn = cast("Attention", block.attention)
            if attn.kv_cache_manager is None:
                attn.init_kv_cache_manager(batch_size, max_seq_len)
            else:
                attn.kv_cache_manager.reset(batch_size, max_seq_len)

    def free_inference_cache(self):
        for block in self.model.blocks.values():
            assert isinstance(block.attention, Attention)
            cast("Attention", block.attention).kv_cache_manager = None

    def keep_inference_rows(self, keep: torch.Tensor) -> None:
        """
        Drop cache rows for sequences that will not be decoded again.

        :param keep: Boolean mask over the current batch rows, where False means the
            sequence reached a stop token and its cached keys and values are no longer
            needed.
        """
        for block in self.model.blocks.values():
            assert isinstance(block.attention, Attention)
            manager = cast("Attention", block.attention).kv_cache_manager
            if manager is not None:
                manager.keep_rows(keep)

    def forget_model_mode(self) -> None:
        """
        Forget which mode the model was last put in.

        Call this after the underlying model's mode is changed outside this module, so the
        next forward re-applies the mode it needs.
        """
        self._model_mode = None

    def _set_model_mode(self, mode: Literal["train", "eval"]):
        if self._model_mode != mode:
            if mode == "train":
                self.model.train()
            elif mode == "eval":
                self.model.eval()
            else:
                raise ValueError(f"Invalid model mode: {mode}")
            self._model_mode = mode

    @torch.inference_mode()
    def model_forward(self, input_ids: torch.Tensor, **kwargs):
        self._set_model_mode("eval")
        input_ids = move_to_device(input_ids, self.device)
        return self.model(input_ids, **kwargs)

    @torch.inference_mode()
    def generate_batch(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        return_logits: bool = False,
        return_logprobs: bool = False,
        completions_only: bool = False,
        log_timing: bool = True,
        **generation_kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """
        Generate text with autoregressive decoding.

        :param input_ids: Input token IDs of shape ``(batch_size, seq_len)``.
        :param attention_mask: Optional attention mask of shape ``(batch_size, seq_len)``. This
            should be a *left-padding* mask, not an arbitrary attention mask. If not provided, the
            model will assume there are no left-padding tokens.
        :param return_logits: If ``True``, return logits along with generated tokens.
        :param return_logprobs: If ``True``, return log probabilities *for the generated tokens*
            along with generated tokens. This is notably more memory efficient than
            ``return_logits``.
        :param completions_only: If ``True``, return only the completions, not the entire sequence.
        :param generation_kwargs: Generation configuration overrides.

        :returns: Tuple of ``(generated_ids, logits, logprobs)`` where:
            - ``generated_ids``: Generated token IDs of shape ``(batch_size, output_length)``.
            - ``logits``: Logits of the newly generated positions if ``return_logits=True``,
              else ``None``. Shape: ``(batch_size, new_tokens, vocab_size)``.
            - ``logprobs``: Log probabilities of generated tokens if ``return_logprobs=True``,
              else ``None``. Shape: ``(batch_size, new_tokens)``.

        Sequences that reach a stop token stop being decoded, so a batch whose sequences
        finish at different times does not pay for the stragglers. Their remaining
        positions are the padding token in ``generated_ids`` and zero in ``logits`` and
        ``logprobs``.
        """
        result = self._generate(
            input_ids,
            attention_mask=attention_mask,
            return_logits=return_logits,
            return_stats=return_logprobs,
            completions_only=completions_only,
            log_timing=log_timing,
            **generation_kwargs,
        )
        return result.generated_ids, result.logits, result.logprobs

    @torch.inference_mode()
    def generate_batch_with_stats(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        completions_only: bool = False,
        log_timing: bool = True,
        **generation_kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generate text and report the distribution each token was drawn from.

        This is :meth:`generate_batch` for callers that need the policy's own log
        probabilities and entropy for the tokens they just sampled, such as an importance
        ratio between this rollout and a later update. Computing them here costs one
        reduction over the vocabulary per step, where re-scoring the sequences afterwards
        costs a whole forward pass over them.

        :param input_ids: Input token IDs of shape ``(batch_size, seq_len)``.
        :param attention_mask: Optional left-padding mask of shape ``(batch_size, seq_len)``.
        :param completions_only: If ``True``, return only the completions, not the entire sequence.
        :param generation_kwargs: Generation configuration overrides.

        :returns: Tuple of ``(generated_ids, logprobs, entropies)``. The statistics have
            shape ``(batch_size, new_tokens)`` and describe the tempered distribution for
            the corresponding step. Positions after a sequence's stop token are zero.
        """
        result = self._generate(
            input_ids,
            attention_mask=attention_mask,
            return_logits=False,
            return_stats=True,
            completions_only=completions_only,
            log_timing=log_timing,
            **generation_kwargs,
        )
        assert result.logprobs is not None
        assert result.entropies is not None
        return result.generated_ids, result.logprobs, result.entropies

    def _generate(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None,
        return_logits: bool,
        return_stats: bool,
        completions_only: bool,
        log_timing: bool,
        **generation_kwargs,
    ) -> _GenerationResult:
        """Run the decode loop shared by the public entry points."""
        start_time = time.perf_counter()

        # Replace generation config with any overrides.
        generation_config = self._generation_config.replace(**generation_kwargs)
        eos = generation_config.eos_token_id
        pad = generation_config.pad_token_id

        input_ids = move_to_device(input_ids, self.device)
        batch_size, prompt_len = input_ids.shape
        stop_tokens = (
            torch.tensor(generation_config.stop_token_ids, device=self.device, dtype=torch.int32)
            if generation_config.stop_token_ids is not None
            else None
        )

        if generation_config.max_new_tokens is not None:
            max_length = prompt_len + generation_config.max_new_tokens
        elif generation_config.max_length is not None:
            max_length = generation_config.max_length
        else:
            # Generate until EOS or stop tokens or OOM, widening the output as we go.
            max_length = None
        new_token_capacity = 1 if max_length is None else max_length - prompt_len

        # Decode writes into preallocated buffers instead of reallocating the whole
        # prefix every step. Column ``prompt_len + step`` holds the token that step
        # produced. The logits and log probabilities of that step live in column
        # ``step`` of their own buffers, which omit the prompt positions.
        generated = input_ids.new_full((batch_size, prompt_len + new_token_capacity), pad)
        generated[:, :prompt_len] = input_ids
        logits_out: torch.Tensor | None = None
        # Statistics are always accumulated in FP32, so their buffers are sized up front.
        logprobs_out = (
            input_ids.new_zeros((batch_size, new_token_capacity), dtype=torch.float32)
            if return_stats
            else None
        )
        entropies_out = None if logprobs_out is None else torch.zeros_like(logprobs_out)

        # Timing stats
        time_to_first_token = None
        decode_start_time = None
        setup_time = None
        tokens_generated = 0

        prefill_cache_leftpad = None
        if generation_config.use_cache:
            if attention_mask is None:
                attention_mask = torch.ones_like(input_ids, dtype=torch.bool, device=self.device)
            prefill_cache_leftpad = attention_mask_to_cache_leftpad(attention_mask).to(self.device)

        # Initialize/Reset the inference cache
        if generation_config.use_cache:
            if max_length is None:
                raise OLMoConfigurationError(
                    "max_length or max_new_tokens must be provided if use_cache is True"
                )
            self.prepare_inference_cache(batch_size, max_length)
        else:
            self.free_inference_cache()

        pbar = tqdm(
            desc="Generating tokens",
            unit="tokens",
            total=(max_length - prompt_len) if max_length is not None else None,
            disable=not log_timing,
            miniters=10,
            colour="blue",
        )
        pos = prompt_len
        active = torch.arange(batch_size, device=self.device)
        while active.numel() and (max_length is None or pos < max_length):
            step = pos - prompt_len
            generated = _widen(generated, pos + 1, pad)

            # Determine model inputs based on if we are prefilling or decoding
            is_first_forward = pos == prompt_len
            input_ids_for_model = (
                generated.index_select(0, active)[:, :pos]
                if (is_first_forward or not generation_config.use_cache)
                else generated[active, pos - 1 : pos]
            )
            cache_leftpad = (
                prefill_cache_leftpad if is_first_forward and generation_config.use_cache else None
            )

            # Forward pass - handles both prefill and decode phases
            forward_start_time = time.perf_counter()
            next_token_logits = self.model(  # (batch_size, seq_len=1, vocab_size)
                input_ids_for_model,
                logits_to_keep=1,
                cache_leftpad=cache_leftpad if generation_config.use_cache else None,
            )

            next_tokens, step_logprobs, step_entropies = sample_next_token(
                next_token_logits.squeeze(1),
                do_sample=generation_config.do_sample,
                temperature=generation_config.temperature,
                top_k=generation_config.top_k,
                top_p=generation_config.top_p,
                with_stats=return_stats,
            )

            if return_logits:
                if logits_out is None:
                    logits_out = next_token_logits.new_zeros(
                        (batch_size, new_token_capacity, next_token_logits.shape[-1])
                    )
                logits_out = _widen(logits_out, step + 1, 0)
                logits_out[active, step] = next_token_logits.squeeze(1)
            if logprobs_out is not None:
                assert entropies_out is not None
                assert step_logprobs is not None
                assert step_entropies is not None
                logprobs_out = _widen(logprobs_out, step + 1, 0)
                entropies_out = _widen(entropies_out, step + 1, 0)
                logprobs_out[active, step] = step_logprobs
                entropies_out[active, step] = step_entropies

            generated[active, pos] = next_tokens
            pos += 1

            # Retire sequences that reached a stop token so later steps skip them. The
            # columns they will not generate keep the padding the buffer was filled with.
            stop_hit = next_tokens.eq(eos)
            if stop_tokens is not None:
                stop_hit |= next_tokens.unsqueeze(-1).eq(stop_tokens).any(dim=-1)
            done = stop_hit.nonzero(as_tuple=True)[0]
            if done.numel():
                if done.numel() == active.numel():
                    active = active[:0]
                else:
                    active = active[~stop_hit]
                    if generation_config.use_cache:
                        self.keep_inference_rows(~stop_hit)

            if log_timing and tokens_generated == 0:
                torch.cuda.synchronize()
                decode_start_time = time.perf_counter()
                time_to_first_token = decode_start_time - forward_start_time
                setup_time = forward_start_time - start_time
            tokens_generated += 1
            pbar.update(1)
        pbar.close()

        generated = generated[:, :pos]
        if completions_only:
            generated = generated[:, prompt_len:]
            # NOTE: completions_only does not apply to logits or statistics. They are already
            # computed only for the generated positions.

        if log_timing:
            torch.cuda.synchronize()
            end_time = time.perf_counter()
            total_time = end_time - start_time
            total_tokens = generated.numel()
            prefill_tokens = prompt_len * batch_size
            completion_tokens = tokens_generated * batch_size
            tokens_per_sec_total = total_tokens / total_time
            tokens_per_sec_per_seq = tokens_generated / total_time
            pad_count = (generated == pad).sum().item()
            pad_percentage = (pad_count / total_tokens) * 100 if total_tokens > 0 else 0.0

            stats_lines = [
                f"\n{'=' * 60}",
                "GENERATION STATISTICS",
                f"  Batch size: {batch_size:,} | Prompt len: {prompt_len:,} tokens",
                f"  Tokens generated: {tokens_generated:,} per sequence | Total: {total_tokens:,}",
                f"  Seq length: {prompt_len:,} → {prompt_len + tokens_generated:,}",
                f"  Padding stats: {pad_count:,} / {total_tokens:,} ({pad_percentage:.1f}%)",
            ]
            if decode_start_time and forward_start_time and time_to_first_token:
                decode_time = end_time - decode_start_time
                completion_time = end_time - decode_start_time
                stats_lines.append(
                    "  Throughput:\n"
                    f"    Setup: {setup_time:.3f}s | Prefill: {time_to_first_token:.3f}s | "
                    f"Decode: {decode_time:.3f}s | Total: {total_time:.3f}s\n"
                    f"    Overall TPS: {tokens_per_sec_per_seq:.1f} /seq | "
                    f"{tokens_per_sec_total:.1f} /total\n"
                    f"    Prefill TPS: {prompt_len / time_to_first_token:.1f} /seq | "
                    f"{prefill_tokens / time_to_first_token:.1f} /total\n"
                    f"    Completion TPS: {tokens_generated / completion_time:.1f} /seq | "
                    f"{completion_tokens / completion_time:.1f} /total",
                )

            stats_lines.append(f"{'=' * 60}")
            log_or_print(log, "\n".join(stats_lines))

        return _GenerationResult(
            generated,
            None if logits_out is None else logits_out[:, :tokens_generated],
            None if logprobs_out is None else logprobs_out[:, :tokens_generated],
            None if entropies_out is None else entropies_out[:, :tokens_generated],
        )

    def load_checkpoint(
        self,
        checkpoint_dir: PathOrStr,
        work_dir: PathOrStr,
        process_group: ProcessGroup | None = None,
        pre_download: bool = True,
        load_thread_count: int | None = None,
    ):
        """
        Load model checkpoint.

        Args:
            checkpoint_dir: Path to checkpoint directory
            work_dir: Working directory for caching remote checkpoints
            process_group: Process group for distributed loading
            pre_download: Whether to pre-download remote checkpoints
            load_thread_count: Number of threads to use for loading the checkpoint

        Raises:
            FileNotFoundError: If checkpoint directory doesn't exist
            RuntimeError: If checkpoint loading fails
        """
        work_dir = Path(work_dir)
        if get_fs_local_rank() == 0:
            work_dir.mkdir(parents=True, exist_ok=True)

        checkpoint_dir = normalize_path(checkpoint_dir)
        train_module_dir = join_path(checkpoint_dir, "model_and_optim")
        metadata: Metadata | None = None
        if get_rank(process_group) == 0:
            try:
                metadata = get_checkpoint_metadata(train_module_dir)
            except FileNotFoundError:
                # Try base directory, which could be the case if user is trying to
                # load model weights and not an actual train checkpoint.
                log_or_print(
                    log,
                    f"Checkpoint metadata not found in '{train_module_dir}', "
                    f"trying base directory '{checkpoint_dir}'",
                    level=logging.WARNING,
                )
                metadata = get_checkpoint_metadata(checkpoint_dir)
                train_module_dir = checkpoint_dir

        train_module_dir = broadcast_object(train_module_dir)
        if metadata is None:
            metadata = get_checkpoint_metadata(train_module_dir)

        state_dict = self.state_dict_to_load(metadata)
        load_state_dict(
            train_module_dir,
            state_dict,  # state is loaded into here, in-place
            process_group=process_group,
            pre_download=is_url(checkpoint_dir) and pre_download,
            work_dir=work_dir,
            thread_count=load_thread_count,
        )
        self.load_state_dict(state_dict)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_dir: PathOrStr,
        *,
        transformer_config: TransformerConfig | None = None,
        generation_config: GenerationConfig | None = None,
        process_group: ProcessGroup | None = None,
        work_dir: PathOrStr | None = None,
        pre_download: bool = True,
        load_thread_count: int | None = None,
        dtype: DType | None = None,
        attention_backend: AttentionBackendName | None = None,
        **kwargs,
    ) -> "TransformerGenerationModule":
        """
        Create a GenerationModule from a checkpoint.

        This is a convenience method that combines model initialization and checkpoint loading.

        Args:
            checkpoint_dir: Path to checkpoint directory.
            transformer_config: Configuration for the transformer model. If not provided,
                will be loaded from the checkpoint's config.json file.
            generation_config: Configuration for generation. If not provided, uses default
                GenerationConfig.
            process_group: Process group for distributed checkpoint loading.
            pre_download: Whether to pre-download remote checkpoints.
            load_thread_count: Number of threads to use for loading checkpoint.
            dtype: If provided, build the model with this dtype.
            attention_backend: If provided, override the config to use this attention backend.
            **kwargs: Additional keyword arguments passed to the TransformerGenerationModule
                constructor.

        Returns:
            TransformerGenerationModule instance with loaded checkpoint.

        Raises:
            FileNotFoundError: If checkpoint directory doesn't exist.
            OLMoConfigurationError: If transformer config cannot be determined.
            RuntimeError: If checkpoint loading fails.
        """
        checkpoint_dir = normalize_path(checkpoint_dir)

        # Load transformer config from checkpoint if not provided
        tokenizer_config = None
        if transformer_config is None and get_rank(process_group) == 0:
            config_path = join_path(checkpoint_dir, "config.json")
            try:
                config_dict = load_experiment_config_from_checkpoint(checkpoint_dir)
                # Avoid loading the entire experiment config, since only the transformer config and
                # the tokenizer config are used here.
                transformer_config = TransformerConfig.from_dict(config_dict["model"])
                tokenizer_config = TokenizerConfig.from_dict(config_dict["dataset"]["tokenizer"])
            except (KeyError, RuntimeError) as e:
                raise OLMoConfigurationError(
                    f"Failed to load config from checkpoint at {config_path}: {e}"
                ) from e

        # Create work directory on rank 0. Other ranks get "/tmp", which is only a placeholder
        # until the work dir is broadcast below.
        work_dir = Path(
            work_dir or (tempfile.mkdtemp() if get_rank(process_group) == 0 else "/tmp")  # noqa: S108
        )

        # Broadcast config and work_dir to all ranks
        transformer_config, work_dir, tokenizer_config = broadcast_object(
            (transformer_config, work_dir, tokenizer_config)
        )

        if transformer_config is None:
            raise OLMoConfigurationError(
                "Transformer config is required. Either provide a transformer config or a "
                "checkpoint with a transformer config."
            )

        if generation_config is None:
            if tokenizer_config is None:
                raise OLMoConfigurationError(
                    "Tokenizer config is required to build generation config. Either provide a "
                    "generation config or a checkpoint with a tokenizer config."
                )
            generation_config = GenerationConfig(
                pad_token_id=tokenizer_config.pad_token_id,
                eos_token_id=tokenizer_config.eos_token_id,
            )
            log_or_print(
                log,
                "No generation config provided, using defaults from checkpoint config: "
                f"{generation_config}",
            )

        # Build model and generation module
        if dtype is not None:
            dtype = DType(dtype)
            transformer_config.apply(
                lambda c: setattr(c, "dtype", dtype) if hasattr(c, "dtype") else None
            )

        if attention_backend is not None:
            attention_backend.assert_supported()

            def set_attention_backend(c):
                mixer = getattr(c, "sequence_mixer", None) or getattr(c, "attention", None)
                if mixer is None and hasattr(c, "backend"):
                    mixer = c
                if mixer is not None and hasattr(mixer, "backend"):
                    mixer.backend = attention_backend

            transformer_config.apply(set_attention_backend)

        log_or_print(log, f"{transformer_config}")
        log_or_print(log, f"{generation_config}")
        model = transformer_config.build()
        generation_module = cls(model, generation_config, **kwargs)

        # Load checkpoint
        generation_module.load_checkpoint(
            checkpoint_dir=checkpoint_dir,
            process_group=process_group,
            work_dir=work_dir,
            pre_download=pre_download,
            load_thread_count=load_thread_count,
        )

        return generation_module

    @classmethod
    @torch.no_grad()
    def from_checkpoints(
        cls,
        checkpoint_dirs: list[PathOrStr],
        dtype: DType | None = None,
        **kwargs,
    ) -> "TransformerGenerationModule":
        if len(checkpoint_dirs) == 1:
            return cls.from_checkpoint(checkpoint_dirs[0], dtype=dtype, **kwargs)

        log.info("Merging %d checkpoints", len(checkpoint_dirs))

        # Override device to CPU for intermediate checkpoint loading to save GPU memory
        cpu_kwargs = kwargs.copy()
        cpu_kwargs["device"] = torch.device("cpu")

        log.info(
            "Loading checkpoints on CPU for merging, will transfer to target device at the end"
        )
        log.info("Merging %s", checkpoint_dirs[0])
        first_generation_module = cls.from_checkpoint(
            checkpoint_dirs[0], dtype=DType.float32, **cpu_kwargs
        )

        # Get the state dict from the first module to use as accumulator
        merged_state_dict = first_generation_module.state_dict()

        # Free the first module since we have its state dict
        del first_generation_module
        release_memory()

        # Average weights from all checkpoints
        for i, checkpoint_dir in enumerate(checkpoint_dirs[1:], start=2):
            log.info("Merging %s", checkpoint_dir)
            next_generation_module = cls.from_checkpoint(
                checkpoint_dir, dtype=DType.float32, **cpu_kwargs
            )
            next_state_dict = next_generation_module.state_dict()
            del next_generation_module

            # Average the weights
            for key in merged_state_dict["model"]:
                target_tensor = merged_state_dict["model"][key]
                if torch.is_tensor(target_tensor) and torch.is_floating_point(target_tensor):
                    source_tensor = next_state_dict["model"].pop(key)
                    assert target_tensor.shape == source_tensor.shape
                    # in-place operations for better memory consumption
                    target_tensor.mul_((i - 1) / i).add_(source_tensor, alpha=1.0 / i)
                    del target_tensor
                    del source_tensor

            # Free memory from the temporary module and run garbage collection
            del next_state_dict
            release_memory()

        # Now load the final model on the target device with the correct dtype
        if dtype == DType.float32:
            # If target dtype is float32, we can reuse the merged state dict
            log.info("Loading merged checkpoint with dtype float32")
            final_generation_module = cls.from_checkpoint(
                checkpoint_dirs[0], dtype=DType.float32, **kwargs
            )
            final_generation_module.load_state_dict(merged_state_dict)
            return final_generation_module

        # Otherwise, load with the target dtype and convert the merged weights
        log.info("Loading merged checkpoint with dtype %s", dtype)
        final_generation_module = cls.from_checkpoint(checkpoint_dirs[0], dtype=dtype, **kwargs)
        final_state_dict = final_generation_module.state_dict()
        assert merged_state_dict["model"].keys() == final_state_dict["model"].keys()

        # Convert merged state dict to the target dtype
        for key in merged_state_dict["model"]:
            merged_state_dict_tensor = merged_state_dict["model"][key]
            if not torch.is_tensor(merged_state_dict_tensor):
                continue
            final_state_dict_tensor = final_state_dict["model"][key]
            if not torch.is_tensor(final_state_dict_tensor):
                continue
            if merged_state_dict_tensor.dtype != final_state_dict_tensor.dtype:
                merged_state_dict["model"][key] = merged_state_dict_tensor.to(
                    final_state_dict_tensor.dtype
                )

        final_generation_module.load_state_dict(merged_state_dict)

        release_memory()

        return final_generation_module
