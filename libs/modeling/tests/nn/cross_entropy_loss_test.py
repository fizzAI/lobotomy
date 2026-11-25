
import torch

from lobotomy.modeling.nn.cross_entropy_loss import CrossEntropyLoss


def compute_loss(
    loss_fn: CrossEntropyLoss,
    logits: torch.Tensor,
    labels: torch.Tensor,
    batch_num_tokens_for_loss: torch.Tensor,
) -> torch.Tensor:
    ce_loss, z_loss = loss_fn(logits, labels, batch_num_tokens_for_loss)

    loss = ce_loss
    if z_loss is not None:
        loss += z_loss

    if loss_fn.reduction != "none":
        assert loss.shape == (), f"{loss}"
    else:
        assert loss.shape == labels.shape
        loss = loss.sum()

    return loss


