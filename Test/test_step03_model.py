"""Step03 独立验收：只依赖模型模块和 PyTorch。"""

import pytest
import torch
import torch.nn.functional as F

from Step03_model.model00_configure.model00_config import BaseModelConfig
from Step03_model.model01_components.component06_kv_cache import KVCache
from Step03_model.model03_GPT_model.gpt_model import GPT


def make_model(mlp_type="swiglu", n_kv_heads=2):
    torch.manual_seed(42)
    return GPT(BaseModelConfig(
        vocab_size=32, context_length=8, d_model=32, n_layers=2,
        n_heads=4, n_kv_heads=n_kv_heads, d_ff=64, mlp_type=mlp_type,
    ))


@pytest.mark.parametrize("mlp_type,n_kv_heads", [("swiglu", 2), ("relu2", 4)])
def test_forward_backward(mlp_type, n_kv_heads):
    model = make_model(mlp_type, n_kv_heads)
    x = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    y = torch.tensor([[2, 3, 4, 5], [6, 7, 8, 9]])
    logits = model(x)
    assert logits.shape == (2, 4, 32)
    assert torch.isfinite(logits).all()
    assert model.lm_head.weight is model.embedding.embedding.weight
    loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
    loss.backward()
    for param in model.parameters():
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()
    assert model.embedding.embedding.weight.grad.abs().sum() > 0


@torch.inference_mode()
def test_causal_attention():
    model = make_model().eval()
    a = model(torch.tensor([[1, 2, 3, 4, 5]]))
    b = model(torch.tensor([[1, 2, 3, 9, 10]]))
    # 改变未来 Token，不应该影响前 3 个位置的预测。
    torch.testing.assert_close(a[:, :3], b[:, :3], atol=1e-6, rtol=1e-5)
    assert not torch.allclose(a[:, 3:], b[:, 3:])


@torch.inference_mode()
def test_kv_cache_matches_full_forward():
    model = make_model().eval()
    x = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    expected = model(x)
    caches = [KVCache(8) for _ in model.blocks]
    # Prefill 后逐 Token Decode，并检查 Cache 的实际长度。
    parts = [model(x[:, :3], kv_cache=caches)]
    for i in range(3, x.size(1)):
        parts.append(model(x[:, i:i + 1], kv_cache=caches))
        assert all(cache.length == i + 1 for cache in caches)
    torch.testing.assert_close(torch.cat(parts, dim=1), expected, atol=1e-6, rtol=1e-5)
    assert all(cache.key.shape == (1, 2, 8, 8) for cache in caches)
    with pytest.raises(ValueError, match="Position out of range"):
        model(torch.tensor([[9]]), kv_cache=caches)
    # 单独验证 KVCache 自身的容量限制。
    with pytest.raises(ValueError, match="capacity"):
        caches[0].append(torch.zeros(1, 2, 1, 8), torch.zeros(1, 2, 1, 8))


@torch.inference_mode()
def test_cache_replication():
    model = make_model().eval()
    prompt = torch.tensor([[1, 2, 3]])
    caches = [KVCache(8) for _ in model.blocks]
    model(prompt, kv_cache=caches)
    for cache in caches:
        cache.replicate(2)
        assert cache.length == 3
        torch.testing.assert_close(cache.key[0, :, :3], cache.key[1, :, :3])
    # 两行共享历史前缀，但各自写入不同的新 Token。
    next_ids = torch.tensor([[4], [5]])
    actual = model(next_ids, kv_cache=caches)
    expected = model(torch.cat([prompt.repeat(2, 1), next_ids], dim=1))[:, -1:]
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
