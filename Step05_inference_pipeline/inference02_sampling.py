"""项目决定采样策略，PyTorch 执行过滤、归一化和随机选择。"""
import torch


def sample_next_tokens(logits, greedy, temperature, top_k, forbidden_token_ids, rng):
    if logits.ndim != 2 or not logits.is_floating_point() or logits.numel() == 0:
        raise ValueError("Expected nonempty floating-point logits [B, V]")
    scores = logits.float().clone()
    if forbidden_token_ids:
        scores[:, list(forbidden_token_ids)] = -torch.inf
    if torch.isnan(scores).any() or torch.isposinf(scores).any():
        raise ValueError("Logits contain NaN or positive infinity")
    if not torch.isfinite(scores).any(dim=-1).all():
        raise ValueError("没有可供采样的 Token。")
    if greedy:
        return scores.argmax(dim=-1).tolist()

    indices = None
    if top_k is not None:
        scores, indices = scores.topk(min(top_k, scores.size(-1)), dim=-1)
    # 居中后最大值为 0，低温也不会把最大 logit 缩放到正无穷。
    if temperature < torch.finfo(torch.float32).tiny:
        scores = scores.double()
    scaled = (scores - scores.amax(dim=-1, keepdim=True)) / temperature
    positions = torch.multinomial(scaled.softmax(dim=-1), 1, generator=rng)
    sampled = positions if indices is None else indices.gather(-1, positions)
    return sampled.squeeze(-1).tolist()
