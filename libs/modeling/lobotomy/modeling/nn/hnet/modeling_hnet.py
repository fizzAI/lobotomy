from copy import deepcopy

import torch
import torch.nn.functional as F
from transformers import PreTrainedModel
from transformers.cache_utils import Cache
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast

from .configuration_hnet import HNetHFConfig
from .core import HNetCore


class HNetCache(Cache):
    def __init__(self):
        super().__init__(layers=[])
        self.rows = None
        self.length = 0

    def get_seq_length(self, layer_idx=0):
        return self.length

    def get_max_cache_shape(self, layer_idx=0):
        return -1

    def reorder_cache(self, beam_idx):
        if self.rows is not None:
            self.rows = [deepcopy(self.rows[i]) for i in beam_idx.tolist()]

    def batch_repeat_interleave(self, repeats):
        if self.rows is not None:
            self.rows = [deepcopy(row) for row in self.rows for _ in range(repeats)]

    def batch_select_indices(self, indices):
        self.reorder_cache(indices)


class HNetForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = HNetHFConfig
    base_model_prefix = "model"
    _supports_sdpa = True
    _is_stateful = True
    _tied_weights_keys = {"model.lm_head.weight": "model.embeddings.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = HNetCore(config.hnet)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embeddings

    def set_input_embeddings(self, value):
        self.model.embeddings = value

    def get_output_embeddings(self):
        return self.model.lm_head

    def set_output_embeddings(self, value):
        self.model.lm_head = value

    def _prepare_cache_for_generation(self, generation_config, model_kwargs, *args, **kwargs):
        if generation_config.use_cache:
            if generation_config.cache_implementation is not None:
                raise ValueError("H-Net manages its own hierarchical cache")
            model_kwargs.setdefault("past_key_values", HNetCache())
        return False

    def prepare_inputs_for_generation(
        self, input_ids, past_key_values=None, attention_mask=None, use_cache=True, **kwargs
    ):
        if past_key_values is not None and past_key_values.get_seq_length():
            input_ids = input_ids[:, past_key_values.get_seq_length() :]
        return dict(
            input_ids=input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            use_cache=use_cache,
        )

    def forward(
        self,
        input_ids,
        attention_mask=None,
        past_key_values=None,
        use_cache=None,
        labels=None,
        **kwargs,
    ):
        use_cache = self.config.use_cache if use_cache is None else use_cache
        if labels is not None:
            use_cache = False
        if use_cache and not isinstance(past_key_values, HNetCache):
            if past_key_values is not None and past_key_values.get_seq_length():
                raise ValueError("H-Net requires an HNetCache")
            past_key_values = HNetCache()
        mask = None if attention_mask is None else attention_mask[:, -input_ids.shape[1] :]
        logits, auxiliary, states, _ = self.model.forward_core(
            input_ids,
            mask,
            cache=past_key_values.rows if use_cache else None,
            use_cache=use_cache,
            loss_mask=F.pad(labels[:, 1:] != -100, (0, 1), value=False)
            if labels is not None
            else None,
        )
        if use_cache:
            past_key_values.rows = states
            past_key_values.length += input_ids.shape[1]
        loss = None
        if labels is not None:
            targets = labels[:, 1:]
            denominator = (targets != -100).sum().clamp_min(1)
            loss = (
                F.cross_entropy(
                    logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                    targets.reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
                / denominator
            )
            if self.training:
                loss = loss + auxiliary / denominator
        return CausalLMOutputWithPast(
            loss=loss, logits=logits, past_key_values=past_key_values if use_cache else None
        )
