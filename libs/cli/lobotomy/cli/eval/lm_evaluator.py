import math
from collections.abc import Iterable, Sequence
from typing import Any

import torch
import torch.distributed as dist

from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.data import DataCollator, NumpyFSLDataLoader, NumpyPaddedFSLDataset
from lobotomy.runtime.device import get_default_device
from lobotomy.runtime.distributed import get_fs_local_rank, get_rank, get_world_size

from .evaluator import Evaluator
from .metrics import MeanMetric


class LMEvaluator(Evaluator):
    """
    Language modeling evaluator that computes cross entropy loss and perplexity over one or more
    datasets.

    .. important::
        The :data:`batches` generated from these evaluators must contain a "metadata" field which
        should be a list of dictionaries, and each dictionary item in the list should contain
        a string field called "label" which indicates which dataset the data file is associated
        with, and should be included in the ``labels`` argument to this class.

    :param labels: All of the task labels.
    :param deterministic: See :class:`Evaluator` for details.
    """

    def __init__(
        self,
        *,
        name: str,
        batches: Iterable[dict[str, Any]],
        labels: Sequence[str],
        device: torch.device | None = None,
        deterministic: bool = True,
        byte_level: bool = False,
    ):
        super().__init__(name=name, batches=batches, device=device, deterministic=deterministic)
        self.metrics = {label: MeanMetric(device=device) for label in labels}
        self.byte_level = byte_level
        self.byte_metrics = (
            {label: MeanMetric(device=device) for label in labels} if byte_level else {}
        )
        self.structural_metrics = (
            {label: MeanMetric(device=device) for label in labels} if byte_level else {}
        )

    @classmethod
    def from_numpy_dataset(
        cls,
        dataset: NumpyPaddedFSLDataset,
        *,
        name: str,
        global_batch_size: int,
        collator: DataCollator,
        device: torch.device | None = None,
        dp_process_group: dist.ProcessGroup | None = None,
        seed: int = 0,
        num_threads: int | None = None,
        num_workers: int = 0,
        prefetch_factor: int | None = None,
        deterministic: bool = True,
        byte_level: bool = False,
        prepared: bool = False,
    ) -> "LMEvaluator":
        """
        Initialize an :class:`LMEvaluator` from a
        :class:`~lobotomy.data.numpy_dataset.NumpyPaddedFSLDataset`.

        :param prepared: Skip dataset preparation when a worker-scoped resource cache has
            already prepared this exact dataset.
        """
        labels: set[str] = set()
        for path, metadata in zip(dataset.paths, dataset.metadata, strict=False):
            if "label" not in metadata:
                raise OLMoConfigurationError(
                    f"Missing dataset 'label' in metadata for '{path}' dataset"
                )
            labels.add(metadata["label"])

        if not prepared:
            dataset.prepare()

        device = device or get_default_device()
        data_loader = NumpyFSLDataLoader(
            dataset,
            global_batch_size=global_batch_size,
            collator=collator,
            work_dir=dataset.work_dir,
            seed=seed,
            dp_world_size=get_world_size(dp_process_group),
            dp_rank=get_rank(dp_process_group),
            fs_local_rank=get_fs_local_rank(),
            target_device_type=device.type,
            num_threads=num_threads,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
        )

        return cls(
            name=name,
            batches=data_loader,
            labels=list(labels),
            device=device,
            deterministic=deterministic,
            byte_level=byte_level,
        )

    def update_metrics(
        self,
        batch: dict[str, Any],
        ce_loss: torch.Tensor | None,
        logits: torch.Tensor | None,
    ) -> None:
        # ``logits`` may be ``None`` for a train module that only produces per-token
        # losses. Only ``ce_loss`` (already local per-token values) is needed here.
        del logits
        if ce_loss is None:
            return

        for idx, (metadata, tokens_loss) in enumerate(
            zip(batch["metadata"], ce_loss, strict=False)
        ):
            metric = self.metrics[metadata["label"]]
            if self.byte_level:
                targets = batch["scored_labels"][idx]
                self.byte_metrics[metadata["label"]].update(
                    tokens_loss[(targets >= 0) & (targets < 256)]
                )
                self.structural_metrics[metadata["label"]].update(tokens_loss[targets >= 256])
                metric.update(tokens_loss[targets != -100])
                continue
            if "label_mask" in batch:
                selected_loss = tokens_loss.masked_select(batch["label_mask"][idx])
            else:
                selected_loss = tokens_loss
            metric.update(selected_loss)

    def compute_metrics(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for label in sorted(self.metrics.keys()):
            metric = self.metrics[label]
            # In this case we probably haven't called '.update()' on this metric yet,
            # so we do so here with dummy values. Since we pass 0.0 in for weight this won't
            # affect the final value.
            # This can happen when the evaluator contains multiple tasks/datasets and we didn't
            # get to this one within the current evaluation loop.
            metric.update(0.0, 0.0)
            ce_loss = metric.compute()  # could be nan but that's okay.
            out[f"{label}/CE loss"] = ce_loss
            out[f"{label}/PPL"] = torch.exp(ce_loss)
        for label, metric in self.byte_metrics.items():
            out[f"{label}/BPB"] = metric.compute() / math.log(2)
            out[f"{label}/structural CE loss"] = self.structural_metrics[label].compute()
        return out

    def reset_metrics(self) -> None:
        for metric in [
            *self.metrics.values(),
            *self.byte_metrics.values(),
            *self.structural_metrics.values(),
        ]:
            metric.reset()
