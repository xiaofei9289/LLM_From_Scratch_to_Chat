
import torch
import torch.nn as nn

from .pipeline01_configure import TrainingConfig


def get_parameter_groups(
    model: nn.Module,
    weight_decay: float,
) -> tuple[list, list]:
    """将模型参数划分为 Muon 和 AdamW 参数组。"""

    muon_params = []
    adamw_decay_params = []
    adamw_no_decay_params = []

    # 1. 找到 Transformer Blocks 中的 Linear Weight
    muon_param_ids = set()

    for module in model.blocks.modules():
        if isinstance(module, nn.Linear):
            muon_param_ids.add(id(module.weight))

    # 2. 对所有可训练参数进行分类
    for param in model.parameters():

        if not param.requires_grad:
            continue

        if id(param) in muon_param_ids:
            muon_params.append(param)

        elif param.ndim >= 2:
            adamw_decay_params.append(param)

        else:
            adamw_no_decay_params.append(param)

    # 3. 构建 AdamW 参数组
    adamw_groups = []

    if adamw_decay_params:
        adamw_groups.append({
            "params": adamw_decay_params,
            "weight_decay": weight_decay,
        })

    if adamw_no_decay_params:
        adamw_groups.append({
            "params": adamw_no_decay_params,
            "weight_decay": 0.0,
        })

    return muon_params, adamw_groups


def build_optimizers(
    model: nn.Module,
    config: TrainingConfig,
    *, adamw_only: bool = False,
) -> dict[str, torch.optim.Optimizer]:
    """默认 Muon + AdamW；SFT 可选全参数 AdamW。"""

    muon_params, adamw_groups = get_parameter_groups(
        model,
        config.weight_decay,
    )

    if adamw_only and muon_params:
        adamw_groups.append({"params": muon_params, "weight_decay": config.weight_decay})

    adamw = torch.optim.AdamW(
        adamw_groups,
        lr=config.learning_rate,
        betas=config.betas,
        fused=True if config.fused_adamw else None,
    )

    if adamw_only:
        return {"adamw": adamw}

    muon = torch.optim.Muon(
        muon_params,
        lr=config.muon_learning_rate,
        momentum=config.muon_momentum,
        weight_decay=config.weight_decay,
        adjust_lr_fn="match_rms_adamw",
    )

    return {
        "adamw": adamw,
        "muon": muon,
    }
