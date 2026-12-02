import math
from itertools import islice

import torch
from torch import nn
from torch.utils.data import DataLoader

from .pipeline02_loss import compute_loss


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    device: str | torch.device,
    max_batches: int | None = None,
    amp_dtype: torch.dtype | None = None,
    ignore_index: int = -100,
) -> dict[str, float]:
    """计算验证集的平均 Loss 和 Perplexity。"""

    device = torch.device(device)
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    try:
        for input_ids, labels in islice(dataloader, max_batches):
            count = (labels != ignore_index).sum().item()
            if count == 0:
                continue
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(input_ids.to(device))
                loss = compute_loss(logits, labels.to(device), ignore_index=ignore_index, reduction="sum")
            total_loss += loss.item()
            total_tokens += count
    finally:
        model.train(was_training)

    if total_tokens == 0:
        raise ValueError("No valid tokens for evaluation.")
    val_loss = total_loss / total_tokens
    return {"val_loss": val_loss, "perplexity": math.exp(val_loss)}
