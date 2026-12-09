import logging
import time
from dataclasses import dataclass
from typing import Any, ClassVar

import torch

from lobotomy.runtime.accelerator import resolve
from lobotomy.runtime.distributed import get_world_size
from lobotomy.runtime.dtypes import DType
from lobotomy.train.train_module import TransformerTrainModule

from ..common import ReduceType
from .callback import Callback

log = logging.getLogger(__name__)


@dataclass
class SpeedMonitorCallback(Callback):
    """
    Monitors throughput.

    .. important::
        This callback gets added automatically if you don't explicitly configure it.
        If you want to override this callback you should subclass it.
    """

    priority: ClassVar[int] = -2

    num_flops_per_token: int | None = None
    num_params: int | None = None
    device_peak_flops_per_second: int | None = None

    _total_steps: int = 0
    _total_tokens: int = 0
    _total_flops: int = 0
    _start_time: float = 0.0
    _first_step: bool = True
    _step_last_logged: float = 0.0
    _batch_load_start: float = 0.0
    _batch_load_time: float = 0.0
    _step_tokens: int = 0
    _step_seq_len: int = 0
    _step_flops: int = 0
    _step_patch_size: int = 1
    _parallel_degree: int = 1
    _bps_avg: float | None = None
    _tps_avg: float | None = None
    _mfu_avg: float | None = None

    def reset(self):
        self._first_step = True
        self._bps_avg = None

    @property
    def bps_avg(self) -> float | None:
        return self._bps_avg

    @property
    def tps_avg(self) -> float | None:
        return self._tps_avg

    @property
    def mfu_avg(self) -> float | None:
        return self._mfu_avg

    def _get_num_flops_per_token(self, seq_len: int) -> int | None:
        if self.num_flops_per_token is not None:
            return self.num_flops_per_token
        if isinstance(self.trainer.train_module, TransformerTrainModule):
            return self.trainer.train_module.num_flops_per_token(seq_len)
        return None

    def pre_train(self):
        self._first_step = True
        self._batch_load_time = 0.0

        if self.trainer.dp_process_group is not None:
            self._parallel_degree = get_world_size() // get_world_size(
                self.trainer.dp_process_group
            )

        if self.num_params is None and isinstance(
            self.trainer.train_module, TransformerTrainModule
        ):
            self.num_params = self.trainer.train_module.model.num_non_embedding_params

        if (
            self.device_peak_flops_per_second is None
            and isinstance(self.trainer.train_module, TransformerTrainModule)
        ):
            accelerator = resolve(self.trainer.device)
            tm = self.trainer.train_module
            using_half_precision = torch.bfloat16 in (tm.autocast_precision, tm.model.dtype) or (
                tm.dp_config is not None and tm.dp_config.param_dtype == DType.bfloat16
            )
            using_fp8 = getattr(tm.model, "fp8_enabled", False)
            self.device_peak_flops_per_second = accelerator.peak_flops_per_second(
                self.trainer.device,
                reduced_precision=using_half_precision,
                fp8=using_fp8,
            )

            if self.device_peak_flops_per_second is None and accelerator.supports_reduced_precision:
                log.warning(
                    "Unrecognized device %r; the MFU metric will be unavailable. Set "
                    "'device_peak_flops_per_second' on the speed monitor to override.",
                    accelerator.device_name(self.trainer.device),
                )

            log.info(
                "Device: %s, Device peak Flops/s: %s, FP8: %s",
                accelerator.device_name(self.trainer.device),
                self.device_peak_flops_per_second,
                using_fp8,
            )

    def pre_load_batch(self):
        self._batch_load_start = time.perf_counter()

    def post_load_batch(self):
        self._batch_load_time += time.perf_counter() - self._batch_load_start

    def pre_step(self, batch: dict[str, Any]):
        if self._first_step:
            # We don't record the first batch since the first one tends to take
            # unusually long.
            return

        self._total_steps += 1
        if "input_ids" in batch:
            tokens_in_batch = batch["input_ids"].numel()
            self._step_tokens = tokens_in_batch // self._parallel_degree
            self._step_seq_len = batch["input_ids"].shape[1]
            patch = getattr(self.trainer.train_module, "patch", None)
            self._step_patch_size = (
                patch.size if patch is not None and self.step <= patch.patch_steps else 1
            )
            self._step_seq_len //= self._step_patch_size
            self._total_tokens += self._step_tokens

            self._step_flops = 0
            if (
                num_flops_per_token := self._get_num_flops_per_token(self._step_seq_len)
            ) is not None:
                self._step_flops = num_flops_per_token * self._step_tokens // self._step_patch_size
                self._total_flops += self._step_flops

    def post_step(self):
        counter = time.perf_counter()
        self.trainer.record_metric(
            "throughput/device/data loading (s)", self._batch_load_time, reduce_type=ReduceType.max
        )
        batch_load_time = self._batch_load_time
        self._batch_load_time = 0.0

        if self.trainer.global_train_tokens_seen is not None:
            self.trainer.record_metric(
                "throughput/total tokens", self.trainer.global_train_tokens_seen
            )
            raw_tokens = self.trainer.global_train_tokens_seen
            effective_tokens = raw_tokens
            if (patch := getattr(self.trainer.train_module, "patch", None)) is not None:
                patch_tokens = min(raw_tokens, patch.patch_tokens)
                effective_tokens = patch_tokens // patch.size + raw_tokens - patch_tokens
            self.trainer.record_metric("throughput/total raw tokens", raw_tokens)
            self.trainer.record_metric("throughput/total effective tokens", effective_tokens)
            if self.num_params is not None:
                self.trainer.record_metric(
                    "throughput/chinchilla multiple",
                    self.trainer.global_train_tokens_seen / (20 * self.num_params),
                )

        if self._first_step:
            # Now we can start recording.
            self._total_steps = 0
            self._total_tokens = 0
            self._total_flops = 0
            self._start_time = counter
            self._first_step = False
            self._step_last_logged = counter
            return

        step_time = counter - self._step_last_logged
        total_time = counter - self._start_time
        self._step_last_logged = counter

        if self._step_tokens and self._total_tokens:
            tps = self._step_tokens / step_time
            tps_avg = self._total_tokens / total_time
            self._tps_avg = tps_avg
            self.trainer.record_metric("throughput/device/TPS", tps)
            if getattr(self.trainer.train_module, "patch", None) is not None:
                self.trainer.record_metric(
                    "throughput/device/model positions per second", tps / self._step_patch_size
                )
            self.trainer.record_metric("throughput/device/TPS (actual avg)", tps_avg)

        flops_ps: float | None = None
        flops_ps_avg: float | None = None
        if self._step_flops and self._total_flops:
            flops_ps = self._step_flops / step_time
            flops_ps_avg = self._total_flops / total_time
            self.trainer.record_metric("throughput/device/flopsPS", flops_ps)
            self.trainer.record_metric("throughput/device/flopsPS (actual avg)", flops_ps_avg)
            self.trainer.record_metric(
                "throughput/total petaflops", self.trainer.global_train_petaflops
            )

        bps = 1 / step_time
        bps_avg = self._total_steps / total_time
        self._bps_avg = bps_avg
        self.trainer.record_metric("throughput/device/BPS", bps)
        self.trainer.record_metric("throughput/device/BPS (actual avg)", bps_avg)

        data_pct = 100 * batch_load_time / step_time
        self.trainer.record_metric(
            "throughput/device/data loading (%)", data_pct, reduce_type=ReduceType.max
        )

        if (
            self.device_peak_flops_per_second is not None
            and flops_ps is not None
            and flops_ps_avg is not None
        ):
            # model FLOPS utilization
            # For its definition and calculation, please refer to the PaLM paper:
            # https://arxiv.org/abs/2204.02311
            # MFU is computed from FLOPs/sec. This stays correct even if sequence length changes.
            mfu = 100 * flops_ps / self.device_peak_flops_per_second
            mfu_avg = 100 * flops_ps_avg / self.device_peak_flops_per_second
            self._mfu_avg = mfu_avg
            self.trainer.record_metric("throughput/device/MFU", mfu)
            self.trainer.record_metric("throughput/device/MFU (actual avg)", mfu_avg)
