
import torch
import torch.nn.functional as F


def compute_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
    reduction: str = "mean",
) -> torch.Tensor:
    """计算已经完成输入/标签错位的 Next-Token Prediction Loss。"""

    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        labels.reshape(-1),
        ignore_index=ignore_index,
        reduction=reduction,
    )
