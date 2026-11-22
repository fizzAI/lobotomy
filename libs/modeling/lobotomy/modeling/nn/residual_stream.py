import torch
from torch import nn


class ResidualConnection(nn.Module):
    """
    Carries model state across one branch of a block.

    A branch cannot run before deciding what it reads, and its output cannot be
    applied before deciding what it writes. Those are the two halves of a
    residual connection, and they are separate calls so the branch can run in
    between:

    * :meth:`read` returns the branch input and an opaque handle.
    * :meth:`update` takes the branch output and the handle back, and returns the
      new state.

    The handle is the only thing that passes from :meth:`read` to :meth:`update`.
    A connection with nothing to carry returns ``None``. Callers must not inspect
    the handle.
    """

    def read(self, state: torch.Tensor):
        """Return ``(branch_input, handle)`` for the branch that runs next."""
        raise NotImplementedError

    def update(self, state: torch.Tensor, output: torch.Tensor, handle):
        """Return the state with the branch ``output`` folded into it."""
        raise NotImplementedError


class ResidualStream(ResidualConnection):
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

    def read(self, state: torch.Tensor):
        """A plain residual stream feeds the branch the state itself."""
        return state, None

    def update(self, state: torch.Tensor, output: torch.Tensor, handle):
        """Add the branch output to the residual in the configured activation dtype."""
        if self.dtype is not None:
            state = state.to(self.dtype)
            output = output.to(self.dtype)
        return torch.add(state, self.dropout(output), alpha=self.alpha)

    def forward(self, residual: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Add the branch output to the residual in the configured activation dtype."""
        return self.update(residual, x, None)

    def scale_output(self, output: torch.Tensor) -> torch.Tensor:
        """Apply the dtype, dropout and alpha that :meth:`update` gives a branch output.

        Blocks that accumulate branch outputs themselves (rather than adding them
        to one state) use this to share the configuration.
        """
        if self.dtype is not None:
            output = output.to(self.dtype)
        return self.dropout(output) * self.alpha
