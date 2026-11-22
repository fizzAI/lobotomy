import torch

from lobotomy.modeling.generate.generation_module.config import GenerationConfig
from lobotomy.modeling.generate.generation_module.generation_module import GenerationModule
from lobotomy.modeling.generate.sampling import select_next_token

from ..nn.hnet import HNetConfig


class HNetGenerationModule(GenerationModule):
    def __init__(self, model, generation_config=None):
        self.model = model
        self._generation_config = generation_config or GenerationConfig(
            pad_token_id=257, eos_token_id=256, max_new_tokens=256
        )

    @property
    def device(self):
        return self.model.device

    def state_dict(self):
        return {"model": self.model.state_dict()}

    def load_state_dict(self, state_dict):
        self.model.load_state_dict(state_dict["model"])

    @classmethod
    def from_checkpoint(
        cls, checkpoint_dir, *, generation_config=None, dtype=None, device=None, **kwargs
    ):
        from lobotomy.modeling.distributed.checkpoint import (
            load_experiment_config_from_checkpoint,
            load_model_and_optim_state,
        )

        config_dir = str(checkpoint_dir).removesuffix("/model_and_optim")
        experiment = load_experiment_config_from_checkpoint(config_dir)
        config = HNetConfig.from_dict(experiment["model"])
        if dtype is not None:
            config.dtype = dtype
        model = config.build(init_device=device or "cpu")
        path = str(checkpoint_dir).rstrip("/")
        if not path.endswith("/model_and_optim"):
            path += "/model_and_optim"
        load_model_and_optim_state(path, model)
        return cls(model, generation_config)

    @torch.inference_mode()
    def generate_batch(
        self,
        input_ids,
        *,
        attention_mask=None,
        return_logits=False,
        return_logprobs=False,
        completions_only=False,
        log_timing=False,
        **kwargs,
    ):
        config = self._generation_config.replace(**kwargs)
        input_ids = input_ids.to(self.device)
        mask = (
            (input_ids != config.pad_token_id)
            if attention_mask is None
            else attention_mask.to(self.device).bool()
        )
        if not input_ids.shape[1]:
            input_ids = torch.full(
                (input_ids.shape[0], 1), 258, device=self.device, dtype=torch.long
            )
            mask = torch.ones_like(input_ids, dtype=torch.bool)
        empty = ~mask.any(-1)
        if empty.any():
            input_ids = input_ids.clone()
            input_ids[empty, -1] = 258
            mask[empty, -1] = True
        steps = config.max_new_tokens or max(
            0, (config.max_length or input_ids.shape[1] + 256) - input_ids.shape[1]
        )
        generated, logits_history, logprob_history = [], [], []
        finished = torch.zeros(input_ids.shape[0], device=self.device, dtype=torch.bool)
        cache = None
        previous_mode = self.model.training
        self.model.eval()
        try:
            logits, _, cache, _ = self.model.forward_core(
                input_ids, mask, use_cache=config.use_cache
            )
            last = (
                torch.arange(input_ids.shape[1], device=self.device)
                .expand_as(input_ids)
                .masked_fill(~mask, -1)
                .max(-1)
                .values
            )
            next_logits = logits[torch.arange(input_ids.shape[0], device=self.device), last]
            full_ids, full_mask = input_ids, mask
            for _ in range(steps):
                next_logits[:, config.pad_token_id] = -torch.inf
                next_logits[:, 258] = -torch.inf
                token = select_next_token(
                    next_logits,
                    do_sample=config.do_sample,
                    temperature=config.temperature,
                    top_k=config.top_k,
                    top_p=config.top_p,
                )
                token = torch.where(finished, config.pad_token_id, token)
                generated.append(token)
                if return_logits:
                    logits_history.append(next_logits.clone())
                if return_logprobs:
                    logprob_history.append(
                        torch.where(
                            finished,
                            0.0,
                            next_logits.log_softmax(-1).gather(-1, token[:, None]).squeeze(-1),
                        )
                    )
                finished |= token == config.eos_token_id
                for stop in config.stop_token_ids or []:
                    finished |= token == stop
                if finished.all():
                    break
                if config.use_cache:
                    logits, _, cache, _ = self.model.forward_core(
                        token[:, None], (~finished)[:, None], cache=cache, use_cache=True
                    )
                else:
                    full_ids = torch.cat((full_ids, token[:, None]), 1)
                    full_mask = torch.cat((full_mask, (~finished)[:, None]), 1)
                    logits, _, _, _ = self.model.forward_core(full_ids, full_mask)
                next_logits = logits[:, -1]
        finally:
            self.model.train(previous_mode)
        completion = torch.stack(generated, 1) if generated else input_ids[:, :0]
        return (
            completion if completions_only else torch.cat((input_ids, completion), 1),
            torch.stack(logits_history, 1) if logits_history else None,
            torch.stack(logprob_history, 1) if logprob_history else None,
        )

    @torch.inference_mode()
    def stream_text(self, prompt, tokenizer, **kwargs):
        config = self._generation_config.replace(**kwargs)
        ids = torch.tensor(
            [tokenizer.encode(prompt) or [258]], device=self.device, dtype=torch.long
        )
        decoder = tokenizer.incremental_decoder()
        steps = config.max_new_tokens or max(
            0, (config.max_length or ids.shape[1] + 256) - ids.shape[1]
        )
        previous_mode = self.model.training
        self.model.eval()
        cache = None
        try:
            for _ in range(steps):
                logits, _, cache, _ = self.model.forward_core(
                    ids, cache=cache, use_cache=config.use_cache
                )
                scores = logits[:, -1]
                scores[:, config.pad_token_id] = -torch.inf
                scores[:, 258] = -torch.inf
                token = select_next_token(
                    scores,
                    do_sample=config.do_sample,
                    temperature=config.temperature,
                    top_k=config.top_k,
                    top_p=config.top_p,
                )
                value = token.item()
                if value == config.eos_token_id or value in (config.stop_token_ids or []):
                    break
                text = decoder.decode(tokenizer.decode_bytes([value]))
                if text:
                    yield text
                ids = token[:, None] if config.use_cache else torch.cat((ids, token[:, None]), 1)
            tail = decoder.decode(b"", final=True)
            if tail:
                yield tail
        finally:
            self.model.train(previous_mode)
