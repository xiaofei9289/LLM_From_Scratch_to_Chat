"""根据最后一个位置的 Logits，选择下一个 Token（支持批量采样）。"""

import torch


def _sample(
    logits: torch.Tensor,
    greedy: bool,
    temperature: float,
    top_k: int | None,
    forbidden_token_ids: list[int] | None,
    rng: torch.Generator | None,
) -> torch.Tensor:
    # 最后一维始终是词表；每一行独立过滤和采样。
    scores = logits.float().clone()
    if forbidden_token_ids:
        scores[..., forbidden_token_ids] = -float("inf")

    if not torch.isfinite(scores).any(dim=-1).all():
        raise ValueError("没有可供采样的 Token。")

    if greedy:
        return torch.argmax(scores, dim=-1)

    if temperature <= 0:
        raise ValueError("temperature 必须大于 0；确定性生成请使用 greedy=True。")
    if top_k is not None:
        if top_k < 1:
            raise ValueError("top_k 必须 >= 1，或设为 None。")
        k = min(top_k, scores.size(-1))
        values, indices = torch.topk(scores, k, dim=-1)
        probabilities = torch.softmax(values / temperature, dim=-1)
        positions = torch.multinomial(probabilities, num_samples=1, generator=rng)
        return indices.gather(-1, positions).squeeze(-1)

    probabilities = torch.softmax(scores / temperature, dim=-1)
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
    # B=1 保持原有一维采样路径，尽量保留固定 Seed 的结果。
    if logits.size(0) == 1:
        return [sample_next_token(
            logits[0], greedy, temperature, top_k, forbidden_token_ids, rng
        )]
    return _sample(logits, greedy, temperature, top_k, forbidden_token_ids, rng).tolist()
