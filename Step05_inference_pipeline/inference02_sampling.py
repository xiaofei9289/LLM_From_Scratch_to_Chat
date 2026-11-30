"""根据最后一个位置的 Logits，选择下一个 Token（支持批量采样）。"""

import math
from numbers import Integral, Real

import torch


def _probabilities(scores: torch.Tensor, temperature: float) -> torch.Tensor:
    # 正常路径保持旧版计算顺序，避免改变固定 Seed 的采样结果。
    scaled = scores / temperature
    if not ((~torch.isnan(scaled) & ~torch.isposinf(scaled)).all()
            & torch.isfinite(scaled).any(dim=-1).all()):
        # 极小温度或极端 logits：先减最大值，再用 FP64 缩放。
        shifted = scores.double() - scores.amax(dim=-1, keepdim=True).double()
        scaled = shifted / temperature
        # 极小正数在某些后端的除法中可能下溢；最大值始终是 0。
        scaled = torch.where(shifted == 0, 0.0, scaled)
    return torch.softmax(scaled, dim=-1).float()


def _validate_token_id(token, vocab_size, name):
    if isinstance(token, bool) or not isinstance(token, Integral) or not 0 <= token < vocab_size:
        raise ValueError(f"{name} must be an integer in [0, {vocab_size})")


def _sample(
    logits: torch.Tensor,
    greedy: bool,
    temperature: float,
    top_k: int | None,
    forbidden_token_ids: list[int] | None,
    rng: torch.Generator | None,
) -> torch.Tensor:
    # 最后一维始终是词表；每一行独立过滤和采样。
    if not logits.is_floating_point() or logits.numel() == 0:
        raise ValueError("Logits must be a non-empty floating-point tensor")
    scores = logits.float().clone()
    if forbidden_token_ids is not None:
        for token in forbidden_token_ids:
            _validate_token_id(token, scores.size(-1), "forbidden_token_ids")
        if len(forbidden_token_ids):
            scores[..., list(forbidden_token_ids)] = -float("inf")
    if (torch.isnan(scores) | torch.isposinf(scores)).any():
        raise ValueError("Logits contain NaN or positive infinity")

    if not torch.isfinite(scores).any(dim=-1).all():
        raise ValueError("没有可供采样的 Token。")

    if greedy:
        return torch.argmax(scores, dim=-1)

    if (isinstance(temperature, bool) or not isinstance(temperature, Real)
            or not math.isfinite(temperature) or temperature <= 0):
        raise ValueError("temperature 必须是有限正数；确定性生成请使用 greedy=True。")
    if top_k is not None:
        if isinstance(top_k, bool) or not isinstance(top_k, Integral) or top_k < 1:
            raise ValueError("top_k 必须 >= 1，或设为 None。")
        k = min(top_k, scores.size(-1))
        values, indices = torch.topk(scores, k, dim=-1)
        probabilities = _probabilities(values, temperature)
        positions = torch.multinomial(probabilities, num_samples=1, generator=rng)
        return indices.gather(-1, positions).squeeze(-1)

    probabilities = _probabilities(scores, temperature)
    return torch.multinomial(probabilities, num_samples=1, generator=rng).squeeze(-1)


def sample_next_token(
    logits: torch.Tensor,
    greedy: bool = False,
    temperature: float = 1.0,
    top_k: int | None = None,
    forbidden_token_ids: list[int] | None = None,
    rng: torch.Generator | None = None,
) -> int:
    """原有接口：输入 [V]，返回一个 Token ID。"""
    if logits.ndim != 1:
        raise ValueError("sample_next_token expects logits [V]")
    return _sample(logits, greedy, temperature, top_k, forbidden_token_ids, rng).item()


def sample_next_tokens(
    logits: torch.Tensor,
    greedy: bool = False,
    temperature: float = 1.0,
    top_k: int | None = None,
    forbidden_token_ids: list[int] | None = None,
    rng: torch.Generator | None = None,
) -> list[int]:
    """批量接口：输入 [B, V]，每行选择一个 Token ID。"""
    if logits.ndim != 2 or logits.numel() == 0:
        raise ValueError("sample_next_tokens expects non-empty logits [B, V]")
    # B=1 保持原有一维采样路径，尽量保留固定 Seed 的结果。
    if logits.size(0) == 1:
        return [sample_next_token(
            logits[0], greedy, temperature, top_k, forbidden_token_ids, rng
        )]
    return _sample(logits, greedy, temperature, top_k, forbidden_token_ids, rng).tolist()
