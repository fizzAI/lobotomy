import logging
import time
from dataclasses import dataclass
from typing import Any, ClassVar, Dict, Optional

import torch

from lobotomy.modeling.config import DType
from lobotomy.modeling.distributed.utils import get_world_size

from ..common import ReduceType
from lobotomy.train.train_module import TransformerTrainModule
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

    num_flops_per_token: Optional[int] = None
    num_params: Optional[int] = None
    device_peak_flops_per_second: Optional[int] = None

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
    _bps_avg: Optional[float] = None
    _tps_avg: Optional[float] = None
    _mfu_avg: Optional[float] = None

    def reset(self):
        self._first_step = True
        self._bps_avg = None

    @property
    def bps_avg(self) -> Optional[float]:
        return self._bps_avg

    @property
    def tps_avg(self) -> Optional[float]:
        return self._tps_avg

    @property
    def mfu_avg(self) -> Optional[float]:
        return self._mfu_avg

    def _get_num_flops_per_token(self, seq_len: int) -> Optional[int]:
        if self.num_flops_per_token is not None:
            return self.num_flops_per_token
        elif isinstance(self.trainer.train_module, TransformerTrainModule):
            return self.trainer.train_module.num_flops_per_token(seq_len)
        else:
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
            and self.trainer.device.type == "cuda"
            and isinstance(self.trainer.train_module, TransformerTrainModule)
        ):
            device_name = torch.cuda.get_device_name(self.trainer.device)

            tm = self.trainer.train_module
            using_half_precision = (
                tm.autocast_precision == torch.bfloat16
                or tm.model.dtype == torch.bfloat16
                or (tm.dp_config is not None and tm.dp_config.param_dtype == DType.bfloat16)
            )
            using_fp8 = getattr(tm.model, "fp8_enabled", False)

            if using_half_precision:
                dense_correction = 0.5  # listed specs are one-half lower without sparsity
                name = device_name.upper()
                if "H100" in name or "H200" in name:  # same flops
                    # data from https://www.nvidia.com/en-us/data-center/h100/
                    if "NVL" in name:
                        peak = 1671e12 * dense_correction
                    elif "PCIe" in name:
                        peak = 1513e12 * dense_correction
                    else:  # for SXM and other variants
                        peak = 1979e12 * dense_correction
                elif "B200" in name:
                    # data from https://www.nvidia.com/en-us/data-center/hgx/
                    peak = 4.5e15 * dense_correction
                elif "RTX PRO 6000" in name:
                    if "MAX-Q" in name:
                        peak = 438.9e12
                    elif "SERVER" in name:
                        peak = 500e12
                    else:
                        peak = 503.8e12
                elif "RTX 5090" in name:
                    # Blackwell (GB202): ~209.6 TFLOPS BF16 dense.
                    peak = 209.6e12
                else:  # for other GPU types, assume A100
                    # data from https://www.nvidia.com/en-us/data-center/a100/
                    peak = 624e12 * dense_correction
                    log.warning(
                        "Unrecognized GPU type %r; assuming A100 peak of %.0f TFLOPS, so the "
                        "MFU metric will be inaccurate. Set 'device_peak_flops_per_second' on "
                        "the speed monitor to override.",
                        device_name,
                        peak / 1e12,
                    )

                if using_fp8:
                    # FP8 tensor cores run at 2x the BF16 dense rate on Hopper/Blackwell.
                    peak *= 2

                self.device_peak_flops_per_second = int(peak)

            log.info(
                "Device: %s, Device peak Flops/s: %s, FP8: %s",
                device_name,
                self.device_peak_flops_per_second,
                using_fp8,
            )

    def pre_load_batch(self):
        self._batch_load_start = time.perf_counter()

    def post_load_batch(self):
        self._batch_load_time += time.perf_counter() - self._batch_load_start

    def pre_step(self, batch: Dict[str, Any]):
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

        flops_ps: Optional[float] = None
        flops_ps_avg: Optional[float] = None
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
