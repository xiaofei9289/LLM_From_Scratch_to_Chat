"""Step05 验收：采样、Token Streaming、Batch Generation 和 Cache 回退。"""

import pytest
import torch

from Step03_model.model00_configure.model00_config import BaseModelConfig
from Step03_model.model03_GPT_model.gpt_model import GPT
from Step05_inference_pipeline.inference02_sampling import sample_next_token, sample_next_tokens
from Step05_inference_pipeline.inference03_generator import (
    generate_token_ids, generate_batch_token_ids, stream_token_ids, stream_batch_token_ids,
)


def make_model():
    torch.manual_seed(42)
    return GPT(BaseModelConfig(
        vocab_size=32, context_length=8, d_model=32, n_layers=2,
        n_heads=4, n_kv_heads=2, d_ff=64,
    )).eval()


def test_sampling():
    logits = torch.tensor([0.0, 1.0, 3.0, 2.0])
    assert sample_next_token(logits, greedy=True) == 2
    assert sample_next_token(logits, top_k=1) == 2
    assert sample_next_token(logits, greedy=True, forbidden_token_ids=[2]) == 3
    assert sample_next_tokens(torch.stack([logits, logits.flip(0)]), greedy=True) == [2, 1]
    rng = torch.Generator().manual_seed(42)
    draws = [sample_next_token(logits, top_k=2, temperature=0.8, rng=rng) for _ in range(20)]
    assert set(draws) <= {2, 3}
    with pytest.raises(ValueError):
        sample_next_token(logits, forbidden_token_ids=[0, 1, 2, 3])


@pytest.mark.parametrize("prompt_length", [2, 8, 12])
def test_generation_cache_batch_and_stream(prompt_length):
    model = make_model()
    prompt = list(range(prompt_length))
    options = dict(max_new_tokens=5, greedy=True)
    # 短 Prompt、恰好填满窗口、超过窗口三种情况。
    expected = generate_token_ids(model, prompt, use_kv_cache=False, **options)
    assert generate_token_ids(model, prompt, use_kv_cache=True, **options) == expected
    full, generated = expected
    assert len(generated) == 5
    assert full == prompt + generated
    assert list(stream_token_ids(model, prompt, **options)) == generated
    for use_cache in (False, True):
        rows, new_rows = generate_batch_token_ids(
            model, prompt, num_samples=3, use_kv_cache=use_cache, **options,
        )
        assert rows == [full] * 3
        assert new_rows == [generated] * 3
        columns = list(stream_batch_token_ids(
            model, prompt, num_samples=3, use_kv_cache=use_cache, **options,
        ))
        assert columns == [[token] * 3 for token in generated]
    assert prompt == list(range(prompt_length))  # 不应修改调用方的 Prompt


def test_seed_and_eos():
    model = make_model()
    options = dict(num_samples=3, max_new_tokens=5, seed=42, top_k=5)
    first = generate_batch_token_ids(model, [1, 2], **options)
    assert generate_batch_token_ids(model, [1, 2], **options) == first
    # 仅允许 EOS，确保生成在第一轮停止且不会返回 EOS 本身。
    eos = 3
    forbidden = [i for i in range(model.config.vocab_size) if i != eos]
    rows, generated = generate_batch_token_ids(
        model, [1, 2], num_samples=3, greedy=True, eos_token_id=eos,
        forbidden_token_ids=forbidden, max_new_tokens=5,
    )
    assert rows == [[1, 2]] * 3
    assert generated == [[], [], []]
    assert generate_token_ids(model, [1, 2], max_new_tokens=0) == ([1, 2], [])
