"""Step03 独立验收：基础测试与扩展测试，只依赖模型模块和 PyTorch。"""

from dataclasses import replace
import math

import pytest
import torch
import torch.nn.functional as F

from Step03_model.model00_configure.model00_config import BaseModelConfig
from Step03_model.model01_components.component01_embedding import Embedding
from Step03_model.model01_components.component02_norm import RMSNorm
from Step03_model.model01_components.component03_rope import RotaryPositionalEmbedding
from Step03_model.model01_components.component04_attention import CausalSelfAttention
from Step03_model.model01_components.component05_mlp import MLP
from Step03_model.model01_components.component06_kv_cache import KVCache
from Step03_model.model02_transformer_blocks.transformer_block import TransformerBlock
from Step03_model.model03_GPT_model.gpt_model import GPT


# ============================================================
# Step03.2 — 基础自动化测试（保留原有 5 项）
# ============================================================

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


# ============================================================
# Step03.3 — 扩展自动化测试
# ============================================================


def small_config(**kwargs):
    """统一使用小模型配置，避免创建默认的大模型。"""
    config = BaseModelConfig(
        vocab_size=32, context_length=8, d_model=32, n_layers=2,
        n_heads=4, n_kv_heads=2, d_ff=64,
    )
    return replace(config, **kwargs)


@pytest.mark.parametrize("mlp_type,expected_d_ff", [("swiglu", 85), ("relu2", 128)])
def test_config_defaults(mlp_type, expected_d_ff):
    config = small_config(mlp_type=mlp_type, n_kv_heads=None, d_ff=None)
    assert config.n_kv_heads == config.n_heads == 4
    assert config.head_dim == 8
    assert config.d_ff == expected_d_ff


@pytest.mark.parametrize("overrides, message", [
    ({"vocab_size": 0}, "positive"),
    ({"d_model": 30}, "d_model must be divisible"),
    ({"n_kv_heads": 3}, "n_heads must be divisible"),
    ({"d_model": 28}, "head_dim must be even"),
    ({"mlp_type": "invalid"}, "Unsupported MLP type"),
    ({"qk_norm_scale": 0}, "positive"),
    ({"rope_theta": 0}, "positive"),
])
def test_config_invalid(overrides, message):
    with pytest.raises(ValueError, match=message):
        small_config(**overrides)


@torch.no_grad()
def test_embedding_lookup():
    embedding = Embedding(small_config())
    # 使用已知权重，直接检查 Token ID 是否映射到正确的行。
    weight = torch.arange(32 * 32, dtype=torch.float32).reshape(32, 32)
    embedding.embedding.weight.copy_(weight)
    ids = torch.tensor([[0, 3, 3], [31, 1, 2]])
    actual = embedding(ids)
    assert actual.shape == (2, 3, 32)
    torch.testing.assert_close(actual, weight[ids])


@pytest.mark.parametrize("affine", [True, False])
def test_rmsnorm_reference(affine):
    norm = RMSNorm(dim=4, eps=1e-5, affine=affine)
    x = torch.tensor([[1., -2., 3., -4.], [0., 0., 0., 0.]], dtype=torch.bfloat16)
    scale = torch.tensor([1., 2., 3., 4.])
    if affine:
        with torch.no_grad():
            norm.weight.copy_(scale)
    else:
        assert norm.weight is None
        scale = torch.ones(4)
    # 用 RMS 定义直接计算参考答案，同时检查零向量及 dtype。
    expected = x.float() / torch.sqrt(x.float().square().mean(-1, keepdim=True) + 1e-5)
    expected = (expected * scale).to(x.dtype)
    actual = norm(x)
    assert actual.dtype == x.dtype
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@torch.no_grad()
def test_rope_rotation_and_offset():
    rope = RotaryPositionalEmbedding(head_dim=4, max_seq_len=8)
    x = torch.tensor([[[[1., 0., 2., 0.]] * 3]])
    actual = rope(x)
    # 相邻维度配对，频率分别是 1 和 0.01。
    expected = torch.tensor([[
        math.cos(p), math.sin(p), 2 * math.cos(p * 0.01), 2 * math.sin(p * 0.01)
    ] for p in range(3)]).reshape_as(x)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(actual.norm(dim=-1), x.norm(dim=-1))
    torch.testing.assert_close(rope(x[:, :, 1:], start_pos=1), actual[:, :, 1:])
    torch.testing.assert_close(rope(x[:, :, :1]), x[:, :, :1])
    assert rope(x.to(torch.bfloat16)).dtype == torch.bfloat16
    assert not list(rope.parameters())
    assert not rope.state_dict()  # cos/sin 是可重新计算的非持久化 buffer。
    for position in (-1, 6):
        with pytest.raises(ValueError, match="Position out of range"):
            rope(x, start_pos=position)


@pytest.mark.parametrize("n_kv_heads", [4, 2, 1], ids=["MHA", "GQA", "MQA"])
@torch.no_grad()
def test_attention_against_manual_reference(n_kv_heads):
    torch.manual_seed(42)
    config = small_config(n_kv_heads=n_kv_heads, qk_norm_scale=0.5)
    attention = CausalSelfAttention(config).eval()
    rope = RotaryPositionalEmbedding(config.head_dim, config.context_length)
    x = torch.randn(2, 5, config.d_model)
    b, t, _ = x.shape
    h, d = config.n_heads, config.head_dim
    # 独立构造 Q/K/V，不调用 Attention 的内部辅助函数或 SDPA。
    q = (x @ attention.q_proj.weight.T).reshape(b, t, h, d).transpose(1, 2)
    k = (x @ attention.k_proj.weight.T).reshape(b, t, n_kv_heads, d).transpose(1, 2)
    v = (x @ attention.v_proj.weight.T).reshape(b, t, n_kv_heads, d).transpose(1, 2)
    q, k = rope(q), rope(k)
    q = q / torch.sqrt(q.square().mean(-1, keepdim=True) + config.norm_eps)
    k = k / torch.sqrt(k.square().mean(-1, keepdim=True) + config.norm_eps)
    q, k = q * config.qk_norm_scale, k * config.qk_norm_scale
    # 每组 Query Head 对应同一个 KV Head。
    group = torch.arange(h) // (h // n_kv_heads)
    k, v = k[:, group], v[:, group]
    scores = q @ k.transpose(-2, -1) / math.sqrt(d)
    future = torch.ones(t, t, dtype=torch.bool).triu(1)
    probabilities = scores.masked_fill(future, float('-inf')).softmax(dim=-1)
    expected = (probabilities @ v).transpose(1, 2).reshape(b, t, config.d_model)
    expected = expected @ attention.o_proj.weight.T
    actual = attention(x, rope)
    assert actual.shape == x.shape
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("mlp_type", ["swiglu", "relu2"])
@torch.no_grad()
def test_mlp_reference(mlp_type):
    torch.manual_seed(42)
    config = small_config(mlp_type=mlp_type)
    mlp = MLP(config)
    layer = mlp.mlp
    x = torch.randn(2, 3, config.d_model)
    up = x @ layer.up_proj.weight.T
    if mlp_type == "swiglu":
        gate = x @ layer.gate_proj.weight.T
        hidden = gate * torch.sigmoid(gate) * up
    else:
        hidden = up.clamp_min(0).square()
    expected = hidden @ layer.down_proj.weight.T
    actual = mlp(x)
    assert actual.shape == x.shape
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


@torch.no_grad()
def test_transformer_block_residuals():
    torch.manual_seed(42)
    config = small_config()
    block = TransformerBlock(config)
    rope = RotaryPositionalEmbedding(config.head_dim, config.context_length)
    x = torch.randn(2, 4, config.d_model)
    # 检查 Pre-Norm 与两条残差连接的顺序。
    after_attention = x + block.attention(block.attention_norm(x), rope)
    expected = after_attention + block.mlp(block.mlp_norm(after_attention))
    torch.testing.assert_close(block(x, rope), expected)
    # 当两个分支的输出都为零时，Block 应退化为恒等映射。
    block.attention.o_proj.weight.zero_()
    block.mlp.mlp.down_proj.weight.zero_()
    torch.testing.assert_close(block(x, rope), x, atol=0, rtol=0)


def test_model_optional_residuals_and_untied_weights():
    torch.manual_seed(42)
    config = small_config(tie_weights=False, use_residual_scaling=True,
                          use_embedding_residual=True)
    model = GPT(config)
    assert model.lm_head.weight is not model.embedding.embedding.weight
    assert model.lm_head.weight.data_ptr() != model.embedding.embedding.weight.data_ptr()
    torch.testing.assert_close(model.resid_lambdas, torch.ones(config.n_layers))
    torch.testing.assert_close(model.x0_lambdas, torch.zeros(config.n_layers))
    # 设置非默认系数，防止测试仅验证默认恒等行为。
    with torch.no_grad():
        model.resid_lambdas.copy_(torch.tensor([0.8, 1.2]))
        model.x0_lambdas.copy_(torch.tensor([0.3, -0.2]))
    ids = torch.tensor([[1, 2, 3, 4]])
    x0 = model.embedding(ids)
    x = x0
    for i, block in enumerate(model.blocks):
        x = block(model.resid_lambdas[i] * x + model.x0_lambdas[i] * x0, model.rope)
    expected = model.lm_head(model.final_norm(x))
    logits = model(ids)
    torch.testing.assert_close(logits, expected)
    F.cross_entropy(logits.flatten(0, 1), torch.tensor([2, 3, 4, 5])).backward()
    for param in (model.resid_lambdas, model.x0_lambdas):
        assert param.grad is not None and torch.isfinite(param.grad).all()
        assert param.grad.abs().sum() > 0


@torch.inference_mode()
def test_static_cache_storage_and_guards():
    cache = KVCache(4)
    k = torch.arange(16, dtype=torch.float32).reshape(1, 2, 2, 4)
    v = k + 100
    assert cache.length == 0 and cache.key is None and cache.value is None
    actual_k, actual_v = cache.append(k, v)
    torch.testing.assert_close(actual_k, k)
    torch.testing.assert_close(actual_v, v)
    assert cache.key.shape == cache.value.shape == (1, 2, 4, 4)
    pointers = (cache.key.data_ptr(), cache.value.data_ptr())
    new_k, new_v = k[:, :, :1] + 20, v[:, :, :1] + 20
    actual_k, actual_v = cache.append(new_k, new_v)
    assert cache.length == 3
    assert pointers == (cache.key.data_ptr(), cache.value.data_ptr())
    torch.testing.assert_close(actual_k, torch.cat([k, new_k], dim=2))
    torch.testing.assert_close(actual_v, torch.cat([v, new_v], dim=2))
    with pytest.raises(ValueError, match="shape mismatch"):
        cache.append(new_k, v)
    with pytest.raises(ValueError, match="shape mismatch"):
        cache.append(new_k.repeat(2, 1, 1, 1), new_v.repeat(2, 1, 1, 1))
    with pytest.raises(ValueError, match="capacity"):
        cache.append(k, v)
    assert cache.length == 3
    torch.testing.assert_close(cache.key[:, :, :3], torch.cat([k, new_k], dim=2))
    torch.testing.assert_close(cache.value[:, :, :3], torch.cat([v, new_v], dim=2))


@pytest.mark.parametrize("n_kv_heads", [4, 2, 1], ids=["MHA", "GQA", "MQA"])
@torch.inference_mode()
def test_chunked_cache_decode(n_kv_heads):
    model = make_model(n_kv_heads=n_kv_heads).eval()
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8], [8, 7, 6, 5, 4, 3, 2, 1]])
    expected = model(ids)
    caches = [KVCache(8) for _ in model.blocks]
    # Prefill 2 个 Token，随后分块 Decode，验证非零偏移因果掩码。
    parts = []
    for start, end in [(0, 2), (2, 5), (5, 8)]:
        parts.append(model(ids[:, start:end], kv_cache=caches))
        for cache in caches:
            assert cache.length == end
            assert cache.key.shape == cache.value.shape == (2, n_kv_heads, 8, 8)
    torch.testing.assert_close(torch.cat(parts, dim=1), expected, atol=1e-6, rtol=1e-5)


def test_model_cache_contract():
    model = make_model()
    ids = torch.tensor([[1, 2]])
    caches = [KVCache(8) for _ in model.blocks]
    with torch.no_grad(), pytest.raises(ValueError, match="eval mode"):
        model(ids, kv_cache=caches)
    model.eval()
    with torch.enable_grad(), pytest.raises(ValueError, match="disabled gradients"):
        model(ids, kv_cache=caches)
    with torch.inference_mode():
        with pytest.raises(ValueError, match="one KV Cache"):
            model(ids, kv_cache=caches[:1])
        with pytest.raises(ValueError, match="distinct KV Cache"):
            model(ids, kv_cache=[caches[0]] * 2)
        caches[0].append(torch.zeros(1, 2, 1, 8), torch.zeros(1, 2, 1, 8))
        with pytest.raises(ValueError, match="lengths mismatch"):
            model(ids, kv_cache=caches)


@pytest.mark.parametrize("field,value", [
    ("qk_norm_scale", math.nan),
    ("qk_norm_scale", math.inf),
    ("qk_norm_scale", -math.inf),
    ("qk_norm_scale", True),
    ("norm_eps", math.nan),
    ("norm_eps", math.inf),
    ("norm_eps", False),
    ("rope_theta", math.nan),
    ("rope_theta", -math.inf),
])
def test_config_rejects_non_finite_or_invalid_float_values(field, value):
    with pytest.raises(ValueError, match=field):
        small_config(**{field: value})


@pytest.mark.parametrize("field", ["tie_weights", "use_residual_scaling", "use_embedding_residual"])
def test_config_rejects_non_boolean_architecture_flags(field):
    with pytest.raises(ValueError, match=field):
        small_config(**{field: 1})


@pytest.mark.parametrize("capacity", [0, -1, True, 1.5])
def test_kv_cache_requires_positive_integer_capacity(capacity):
    with pytest.raises(ValueError, match="max_seq_len"):
        KVCache(capacity)


def test_kv_cache_rejects_dtype_device_and_state_mismatch_before_write():
    cache = KVCache(4)
    k = torch.randn(1, 2, 1, 4)
    v = torch.randn_like(k)
    cache.append(k, v)
    old_length = cache.length
    old_key = cache.key[:, :, :old_length].clone()
    old_value = cache.value[:, :, :old_length].clone()

    with pytest.raises(ValueError, match="dtype mismatch"):
        cache.append(k.to(torch.bfloat16), v.to(torch.bfloat16))
    with pytest.raises(ValueError, match="device mismatch"):
        cache.append(k.to("meta"), v.to("meta"))
    assert cache.length == old_length
    torch.testing.assert_close(cache.key[:, :, :old_length], old_key)
    torch.testing.assert_close(cache.value[:, :, :old_length], old_value)

    cache.value = None
    with pytest.raises(ValueError, match="state is incomplete"):
        cache.append(k, v)
    assert cache.length == old_length


@pytest.mark.parametrize("num_samples", [0, -1, True, 1.5])
def test_kv_cache_replicate_requires_positive_integer(num_samples):
    cache = KVCache(4)
    k = torch.randn(1, 2, 1, 4)
    cache.append(k, k.clone())
    with pytest.raises(ValueError, match="num_samples"):
        cache.replicate(num_samples)


def test_gpt_runtime_configuration_is_public_and_checkpoint_neutral():
    model = make_model()
    state_keys = tuple(model.state_dict())
    parameter_ids = tuple(id(parameter) for parameter in model.parameters())

    model.configure_runtime(native_gqa=True, bf16_residual=True)
    assert model.bf16_residual is True
    assert all(block.attention.native_gqa is True for block in model.blocks)

    model.configure_runtime(native_gqa=False, bf16_residual=False)
    assert model.bf16_residual is False
    assert all(block.attention.native_gqa is False for block in model.blocks)
    assert tuple(model.state_dict()) == state_keys
    assert tuple(id(parameter) for parameter in model.parameters()) == parameter_ids

    with pytest.raises(ValueError, match="native_gqa"):
        model.configure_runtime(native_gqa=1, bf16_residual=False)
    with pytest.raises(ValueError, match="bf16_residual"):
        model.configure_runtime(native_gqa=False, bf16_residual=1)
