import math

import torch
import torch.nn.functional as F

from lobotomy.modeling.metrics import ReduceType
from lobotomy.modeling.nn.lm_head import LMOutputWithLoss

from .core import HNetCore, Stack


class HNet(HNetCore):
    is_moe = False
    mtp = None
    engrams = None
    _compile_enabled = False

    # H-Net is trained single-device or data-parallel only. The trainer reads these flags
    # instead of importing this module, so the modeling and train packages stay below it.
    supports_tensor_parallel = False
    supports_context_parallel = False
    supports_expert_parallel = False
    supports_pipeline_parallel = False
    supports_float8 = False
    supports_patch_training = False
    supports_matrix_optim = True

    def __init__(self, config):
        super().__init__(config.core_config())
        self.config = config
        self.reset_auxiliary_metrics()

    @property
    def device(self):
        return self.embeddings.weight.device

    @property
    def dtype(self):
        return self.embeddings.weight.dtype

    @property
    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    @property
    def num_non_embedding_params(self):
        return self.num_params - self.embeddings.weight.numel()

    @property
    def num_active_params(self):
        return self.num_params

    @property
    def num_active_non_embedding_params(self):
        return self.num_non_embedding_params

    def init_weights(self, *, device=None, **kwargs):
        if self.device.type == "meta":
            self.to_empty(device=device or "cpu")
        elif device is not None:
            self.to(device)
        with torch.random.fork_rng(
            devices=[self.device.index] if self.device.type == "cuda" else []
        ):
            torch.manual_seed(self.config.init_seed)
            self.reset_parameters()
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.embeddings.weight

    def forward(
        self,
        input_ids,
        labels=None,
        *,
        attention_mask=None,
        cu_doc_lens=None,
        doc_lens=None,
        max_doc_len=None,
        max_doc_lens=None,
        ignore_index=-100,
        loss_reduction="mean",
        loss_div_factor=None,
        z_loss_multiplier=None,
        return_logits=True,
        **kwargs,
    ):
        for key in ("label_mask", "instance_mask", "metadata", "index", "scored_labels"):
            kwargs.pop(key, None)
        if kwargs:
            raise ValueError(f"Unsupported H-Net forward arguments: {sorted(kwargs)}")
        input_ids = input_ids.to(self.device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        if doc_lens is not None and cu_doc_lens is None:
            from lobotomy.modeling.batch import get_cumulative_document_lengths

            cu_doc_lens = get_cumulative_document_lengths(doc_lens)
        if attention_mask is None:
            attention_mask = input_ids != 257
        loss_mask = None if labels is None else labels.to(self.device) != ignore_index
        logits, auxiliary, _, stats = self.forward_core(
            input_ids, attention_mask, cu_doc_lens=cu_doc_lens, loss_mask=loss_mask
        )
        if labels is None:
            return logits
        labels = labels.to(self.device)
        valid = labels != ignore_index
        ce = F.cross_entropy(
            logits.float().flatten(0, 1),
            labels.flatten(),
            ignore_index=ignore_index,
            reduction="none",
        ).view_as(labels)
        z = logits.float().logsumexp(-1).square() * valid if z_loss_multiplier is not None else None
        if loss_reduction == "none":
            return LMOutputWithLoss(logits if return_logits else None, ce, ce, z)
        denominator = (
            loss_div_factor
            if loss_div_factor is not None
            else (valid.sum().clamp_min(1) if loss_reduction == "mean" else 1)
        )
        ce_loss = ce.sum() / denominator
        z_loss = z.sum() * z_loss_multiplier / denominator if z is not None else None
        objective = (
            ce_loss
            + (auxiliary / denominator if self.training else 0)
            + (z_loss if z_loss is not None else 0)
        )
        if self.training:
            self._stats.extend(stats)
            byte_mask = valid & (labels < 256)
            self._byte_nll = self._byte_nll + (ce.detach() * byte_mask).sum()
            self._bytes = self._bytes + byte_mask.sum()
        return LMOutputWithLoss(logits if return_logits else None, objective, ce_loss, z_loss)

    def reset_auxiliary_metrics(self):
        self._stats = []
        self._byte_nll = 0
        self._bytes = 0

    def compute_auxiliary_metrics(self, reset=True):
        result = {}
        for stage in range(len(self.config.stages)):
            values = [row[stage] for row in self._stats if len(row) > stage]
            if values:
                positions = sum(v[0] for v in values)
                chunks = sum(v[1] for v in values)
                result[f"hnet/stage_{stage}/positions"] = (
                    torch.tensor(positions, device=self.device),
                    ReduceType.sum,
                )
                result[f"hnet/stage_{stage}/chunks"] = (
                    torch.tensor(chunks, device=self.device),
                    ReduceType.sum,
                )
                result[f"hnet/stage_{stage}/compression"] = (
                    torch.tensor(positions / max(chunks, 1), device=self.device),
                    ReduceType.mean,
                )
                result[f"hnet/stage_{stage}/ratio_loss"] = (
                    torch.stack([v[3] for v in values]).mean(),
                    ReduceType.mean,
                )
        if isinstance(self._bytes, torch.Tensor):
            result["hnet/content_bytes"] = (self._bytes, ReduceType.sum)
            result["hnet/content_bits"] = (self._byte_nll / math.log(2), ReduceType.sum)
        if reset:
            self.reset_auxiliary_metrics()
        return result

    def post_batch(self, dry_run=False):
        pass

    def post_optim_step(self):
        pass

    def num_flops_per_token(self, seq_len):
        raise NotImplementedError("H-Net FLOPs depend on observed stage lengths")

    def apply_compile(self, *, mode="default"):
        for module in self.modules():
            if isinstance(module, Stack):
                for block in module.blocks:
                    block.compile(fullgraph=False, dynamic=True, mode=mode)

    def apply_activation_checkpointing(self, mode, **kwargs):
        if str(mode) != "full":
            raise ValueError("H-Net supports explicit full block activation checkpointing")
        for module in self.modules():
            if isinstance(module, Stack):
                module.checkpoint_blocks = True

    def apply_ddp(self, dp_mesh=None, param_dtype=None, **kwargs):
        from torch.distributed._composable.replicate import replicate

        if param_dtype is not None:
            self.to(dtype=param_dtype)
        replicate(self, device_mesh=dp_mesh, find_unused_parameters=True)

    def apply_fsdp(self, dp_mesh=None, param_dtype=None, reduce_dtype=torch.float32, **kwargs):
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

        fully_shard(
            self,
            mesh=dp_mesh,
            mp_policy=MixedPrecisionPolicy(
                param_dtype=param_dtype or self.dtype, reduce_dtype=reduce_dtype
            ),
        )
