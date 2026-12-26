import logging
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from lobotomy.runtime.distributed import get_rank
from lobotomy.utils.exceptions import OLMoEnvironmentError

from .callback import Callback

if TYPE_CHECKING:
    from swanlab.sdk import Run

log = logging.getLogger(__name__)


SWANLAB_API_KEY_ENV_VAR = "SWANLAB_API_KEY"


@dataclass
class SwanLabCallback(Callback):
    """
    Logs metrics to SwanLab from rank 0.

    .. important::
        Requires the ``swanlab`` package and the environment variable ``SWANLAB_API_KEY``.

    .. note::
        This callback logs metrics from every single step to SL, regardless of the value
        of :data:`Trainer.metrics_collect_interval <lobotomy.cli.Trainer.metrics_collect_interval>`.
    """

    enabled: bool = True
    """
    Set to false to disable this callback.
    """

    name: str | None = None
    """
    The name to give the W&B run.
    """

    project: str | None = None
    """
    The W&B project to use.
    """

    entity: str | None = None
    """
    The W&B entity to use.
    """

    group: str | None = None
    """
    The W&B group to use.
    """

    tags: list[str] | None = None
    """
    Tags to assign the run.
    """

    notes: str | None = None
    """
    A note/description of the run.
    """

    config: dict[str, Any] | None = None
    """
    The config to load to W&B.
    """

    cancel_tags: list[str] | None = field(
        default_factory=lambda: ["cancel", "canceled", "cancelled"]
    )
    """
    If you add any of these tags to a run on W&B, the run will cancel itself.
    Defaults to ``["cancel", "canceled", "cancelled"]``.
    """

    cancel_check_interval: int | None = None
    """
    Check for cancel tags every this many steps. Defaults to
    :data:`lobotomy.cli.Trainer.cancel_check_interval`.
    """

    _swanlab = None
    _run_path = None
    _finalized: bool = False
    _initialized: bool = field(default=False, init=False, repr=False)
    _pending_tables: dict[int, dict[str, Any]] = field(default_factory=dict, init=False, repr=False)

    @staticmethod
    def _log_error(operation: str, exc: Exception) -> None:
        log.warning(
            "SwanLab %s failed; training will continue: %s: %s",
            operation,
            type(exc).__name__,
            exc,
        )
        log.debug("SwanLab %s error details", operation, exc_info=exc)

    @property
    def swanlab(self):
        if self._swanlab is None:
            import swanlab

            self._swanlab = swanlab
        return self._swanlab

    @property
    def run(self) -> "Run":
        # pyrefly: ignore[bad-return]
        return self.swanlab.run

    @property
    def run_path(self):
        return self._run_path

    @property
    def finalized(self) -> bool:
        return self._finalized

    def finalize(self, exit_code: int = 0):
        if not self.finalized:
            try:
                if exit_code > 0:
                    log.warning("Finalizing failed SwanLab run...")
                    self.swanlab.finish(state="crashed", error=f"Exit code: {exit_code}")
                else:
                    log.info("Finalizing successful SwanLab run...")
                    self.swanlab.finish()
            except Exception as exc:  # noqa: BLE001 - telemetry must not fail training
                self._log_error("finalization", exc)
            finally:
                self._finalized = True

    def pre_train(self):
        if self.enabled and get_rank() == 0:
            if SWANLAB_API_KEY_ENV_VAR not in os.environ:
                raise OLMoEnvironmentError(f"missing env var '{SWANLAB_API_KEY_ENV_VAR}'")

            try:
                swanlab = self.swanlab
                swanlab_dir = self.trainer.work_dir / "swanlab"
                swanlab_dir.mkdir(parents=True, exist_ok=True)
                run = swanlab.init(
                    dir=swanlab_dir,
                    project=self.project,
                    entity=self.entity,
                    group=self.group,
                    name=self.name,
                    tags=self.tags,
                    notes=self.notes,
                    config=self.config,
                )
                self._initialized = True
                if run is not None and run.mode == "online":
                    self._run_path = run.path
            except Exception as exc:  # noqa: BLE001 - telemetry must not fail training
                self._log_error("initialization", exc)

    def log_metrics(self, step: int, metrics: dict[str, float]):
        if self.enabled and get_rank() == 0 and self._initialized:
            data: dict[str, Any] = dict(metrics)
            data.update(self._pending_tables.pop(step, {}))
            try:
                self.swanlab.log(data, step=step)
            except Exception as exc:  # noqa: BLE001 - telemetry must not fail training
                self._log_error("metric logging", exc)

    def log_table(self, step: int, key: str, columns: list[str], data: list[list[Any]]):
        """Queue a table alongside this step's metrics."""
        if self.enabled and get_rank() == 0 and self._initialized:
            try:
                table = self.swanlab.echarts.Table()
                table.add(columns, data)
            except Exception as exc:  # noqa: BLE001 - telemetry must not fail training
                self._log_error("table creation", exc)
                return
            self._pending_tables.setdefault(step, {})[key] = table

    def post_step(self):
        cancel_check_interval = self.cancel_check_interval or self.trainer.cancel_check_interval
        if self.enabled and get_rank() == 0 and self.step % cancel_check_interval == 0:
            self.trainer.run_bookkeeping_op(
                self.check_if_canceled,
                allow_multiple=False,
                distributed=False,
            )

    def on_error(self, exc: BaseException):
        del exc
        if self.enabled and get_rank() == 0 and self._initialized:
            self.finalize(exit_code=1)

    def close(self):
        if self.enabled and get_rank() == 0 and self._initialized:
            self.finalize()

    def check_if_canceled(self):
        if not (self.enabled and self.cancel_tags and self.run_path):
            return

        try:
            # NOTE: need to re-initialize the API client every time, otherwise
            # I guess it return cached run data.
            api = self.swanlab.Api(api_key=os.environ[SWANLAB_API_KEY_ENV_VAR])
            run = api.run(self.run_path)  # type: ignore[bad-argument-type]
            for tag in run.labels or []:
                if tag["name"].lower() in self.cancel_tags:
                    self.trainer.cancel_run("canceled from SwanLab tag")
                    return
        except Exception as exc:  # noqa: BLE001 - telemetry must not fail training
            # This runs as a bookkeeping op from `post_step`, so a later call will retry it
            # in the background without interrupting training.
            self._log_error("cancel check", exc)
