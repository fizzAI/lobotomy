import torch
import torch.nn as nn


class ResidualStream(nn.Module):
    """
    A parameter-free module that just handles a residual stream connection, like those in a transformer
    block. The benefit of using this module instead of a direct add operation is that the flexible
    to configure hooks for logging or other purposes, like with the
    :class:`lobotomy.modeling.train.callbacks.GAPMonitorCallback`.

    :param dtype: Optional activation dtype for both operands of the residual addition.
    """

    def __init__(self, alpha: float = 1.0, dropout: float = 0.0, dtype: torch.dtype | None = None):
        super().__init__()
        self.dtype = dtype
        self.alpha = alpha
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, residual: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Add the branch output to the residual in the configured activation dtype."""
        if self.dtype is not None:
            residual = residual.to(self.dtype)
            x = x.to(self.dtype)
        return torch.add(residual, self.dropout(x), alpha=self.alpha)
