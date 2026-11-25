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

    # 1. 保存原来的模型模式，并切换到评估模式
    was_training = model.training
    model.eval()

    total_loss = 0.0
    total_tokens = 0

    try:
        # 2. 遍历验证集
        for input_ids, labels in islice(dataloader, max_batches):

            # 统计有效 Token 数量
            num_tokens = (labels != ignore_index).sum().item()

            if num_tokens == 0:
                continue

            input_ids = input_ids.to(device)
            labels = labels.to(device)

            # 3. Forward + Cross-Entropy Loss
            with torch.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=amp_dtype is not None,
            ):
                logits = model(input_ids)

                loss = compute_loss(
                    logits,
                    labels,
                    ignore_index=ignore_index,
                )

            # 4. 按有效 Token 数量累计 Loss
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens

    finally:
        # 5. 恢复原来的模型模式
        model.train(was_training)

    if total_tokens == 0:
        raise ValueError("No valid tokens for evaluation.")

    # 6. 计算整个验证集的平均 Loss
    val_loss = total_loss / total_tokens

    # 7. 返回评估结果
    return {
        "val_loss": val_loss,
        "perplexity": math.exp(val_loss),
    }