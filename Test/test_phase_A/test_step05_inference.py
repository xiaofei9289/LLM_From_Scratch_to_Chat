"""Step05 验收：采样、Token Streaming、Batch Generation 和 Cache 回退。"""

from dataclasses import asdict
import hashlib
from pathlib import Path

import pytest
import torch

from Step03_model.model00_configure.model00_config import BaseModelConfig
from Step03_model.model03_GPT_model.gpt_model import GPT
from Step03_model.model01_components.component06_kv_cache import KVCache
from Step05_inference_pipeline import inference03_generator as generator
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


# ---------------- Step05.3：扩展自动化测试 ----------------

@pytest.mark.parametrize("options, message", [
    ({"temperature": 0}, "temperature"),
    ({"temperature": -1}, "temperature"),
    ({"top_k": 0}, "top_k"),
    ({"top_k": -1}, "top_k"),
])
def test_sampling_invalid_options(options, message):
    with pytest.raises(ValueError, match=message):
        sample_next_token(torch.tensor([1., 2.]), **options)


def test_sampling_reference_and_no_mutation():
    # 使用相同随机数状态，与显式 Softmax + Multinomial 比较。
    logits = torch.tensor([0., 1., 3., 2.])
    original = logits.clone()
    scores = logits.clone()
    scores[2] = -torch.inf
    expected_rng = torch.Generator().manual_seed(17)
    actual_rng = torch.Generator().manual_seed(17)
    expected = [torch.multinomial(torch.softmax(scores / 0.7, dim=-1), 1,
                                  generator=expected_rng).item() for _ in range(20)]
    actual = [sample_next_token(logits, temperature=0.7, forbidden_token_ids=[2],
                                rng=actual_rng) for _ in range(20)]
    assert actual == expected
    assert torch.equal(logits, original)


def test_top_k_reference_and_clamping():
    logits = torch.tensor([0., 1., 3., 2.])
    for k in (2, 20):
        values, indices = logits.topk(min(k, len(logits)))
        a = torch.Generator().manual_seed(19)
        b = torch.Generator().manual_seed(19)
        expected = [indices[torch.multinomial(torch.softmax(values / 0.8, -1), 1,
                                               generator=a)].item() for _ in range(20)]
        actual = [sample_next_token(logits, top_k=k, temperature=0.8, rng=b)
                  for _ in range(20)]
        assert actual == expected


def test_batch_sampling_single_row_and_forbidden():
    logits = torch.tensor([0., 1., 3., 2.])
    a = torch.Generator().manual_seed(42)
    b = torch.Generator().manual_seed(42)
    assert [sample_next_tokens(logits[None], rng=a)[0] for _ in range(10)] == [
        sample_next_token(logits, rng=b) for _ in range(10)]
    assert sample_next_tokens(torch.stack([logits, logits.flip(0)]),
                              greedy=True, forbidden_token_ids=[1, 2]) == [3, 0]
    with pytest.raises(ValueError, match="没有可供采样"):
        sample_next_tokens(torch.tensor([[0., 1.], [-torch.inf, -torch.inf]]))


@pytest.mark.parametrize("prompt, options, message", [
    ([], {}, "at least one token"),
    ([1], {"num_samples": 0}, "num_samples"),
    ([1], {"max_new_tokens": -1}, "max_new_tokens"),
])
def test_generation_invalid_arguments(prompt, options, message):
    with pytest.raises(ValueError, match=message):
        list(stream_batch_token_ids(make_model(), prompt, **options))


def test_zero_generation_does_not_forward(monkeypatch):
    model = make_model()
    def unexpected(*args, **kwargs):
        pytest.fail("max_new_tokens=0 不应执行 Forward")
    monkeypatch.setattr(model, "forward", unexpected)
    assert generate_token_ids(model, [1, 2], max_new_tokens=0) == ([1, 2], [])
    assert generate_batch_token_ids(model, [1, 2], num_samples=3, max_new_tokens=0) == (
        [[1, 2]] * 3, [[], [], []])


def test_prefill_decode_logits():
    model = make_model()
    caches = [KVCache(8) for _ in range(model.config.n_layers)]
    with torch.inference_mode():
        torch.testing.assert_close(generator.prefill(model, [1, 2, 3], caches),
                                   model(torch.tensor([[1, 2, 3]]))[0, -1])
        assert all(c.length == 3 for c in caches)
        torch.testing.assert_close(generator.decode(model, 4, caches),
                                   model(torch.tensor([[1, 2, 3, 4]]))[0, -1])
        for cache in caches:
            cache.replicate(2)
        torch.testing.assert_close(generator.decode(model, [5, 6], caches),
                                   model(torch.tensor([[1, 2, 3, 4, 5],
                                                       [1, 2, 3, 4, 6]]))[:, -1])
        assert all(c.length == 5 and c.key.shape[0] == 2 for c in caches)


@pytest.mark.parametrize("prompt_length, use_cache, expected", [
    (6, True, [(1, 6, True), (3, 1, True), (3, 1, True), (3, 8, False)]),
    (8, True, [(1, 8, True), (3, 8, False), (3, 8, False), (3, 8, False)]),
    (10, True, [(1, 8, False), (3, 8, False), (3, 8, False), (3, 8, False)]),
    (6, False, [(1, 6, False), (3, 7, False), (3, 8, False), (3, 8, False)]),
])
def test_single_prefill_and_window_fallback(monkeypatch, prompt_length, use_cache, expected):
    model = make_model()
    original = model.forward
    calls = []
    def record(ids, **kwargs):
        calls.append((*ids.shape, kwargs.get("kv_cache") is not None))
        assert torch.is_inference_mode_enabled()
        return original(ids, **kwargs)
    monkeypatch.setattr(model, "forward", record)
    generate_batch_token_ids(model, list(range(prompt_length)), num_samples=3,
                             max_new_tokens=4, greedy=True, use_kv_cache=use_cache)
    assert calls == expected


@pytest.mark.parametrize("use_cache", [False, True])
def test_batch_independent_eos(monkeypatch, use_cache):
    # 人工控制采样结果：第 0、1、2 行分别在第 1、2、3 轮结束。
    model = make_model()
    eos = 31
    draws = iter([[eos, 4, 5], [eos, 6], [eos]])
    sizes = []
    def scripted(logits, **kwargs):
        sizes.append(logits.shape[0])
        return next(draws)
    monkeypatch.setattr(generator, "sample_next_tokens", scripted)
    columns = list(stream_batch_token_ids(model, [1, 2], num_samples=3,
                   max_new_tokens=6, eos_token_id=eos, use_kv_cache=use_cache))
    assert columns == [[None, 4, 5], [None, None, 6]]
    assert sizes == [3, 2, 1]
    draws = iter([[eos, 4, 5], [eos, 6], [eos]])
    assert generate_batch_token_ids(model, [1, 2], num_samples=3,
               max_new_tokens=6, eos_token_id=eos, use_kv_cache=use_cache) == (
        [[1, 2], [1, 2, 4], [1, 2, 5, 6]], [[], [4], [5, 6]])


def test_seed_reproducibility_and_global_rng():
    model = make_model()
    state = torch.get_rng_state().clone()
    opts = dict(max_new_tokens=12, top_k=5, seed=42)
    first = generate_token_ids(model, [1, 2], **opts)
    assert generate_token_ids(model, [1, 2], **opts) == first
    assert list(stream_token_ids(model, [1, 2], **opts)) == first[1]
    assert generate_batch_token_ids(model, [1, 2], num_samples=1, **opts) == (
        [first[0]], [first[1]])
    assert torch.equal(torch.get_rng_state(), state)


def test_stream_close_and_model_reuse():
    model = make_model().train()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    stream = stream_token_ids(model, [1, 2], max_new_tokens=5, greedy=True)
    next(stream)
    stream.close()
    assert not torch.is_inference_mode_enabled()
    assert torch.is_grad_enabled()
    assert not model.training
    first = generate_token_ids(model, [3, 4], max_new_tokens=5, greedy=True)
    assert first == generate_token_ids(make_model(), [3, 4], max_new_tokens=5, greedy=True)
    for k, value in model.state_dict().items():
        assert torch.equal(value, before[k])


# 真实 byte-level Tokenizer：256 个基础字节及 BOS / EOS，不需要训练语料。
@pytest.fixture
def byte_tokenizer():
    pytest.importorskip("tiktoken")
    from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
    from Step01_tokenizer.tokenizer01_bpe_core import BpeTables
    specials = {"<|bos|>": 256, "<|eos|>": 257}
    vocab = {i: bytes([i]) for i in range(256)}
    vocab.update({i: text.encode() for text, i in specials.items()})
    return ByteLevelBPETokenizer(BpeTables(vocab, {}, specials))


@pytest.fixture
def inference_files(tmp_path, byte_tokenizer):
    from Step05_inference_pipeline.inference00_config import InferenceConfig
    tokenizer_path = tmp_path / "tokenizer.json"
    byte_tokenizer.save(tokenizer_path)
    torch.manual_seed(42)
    model = GPT(BaseModelConfig(vocab_size=len(byte_tokenizer.vocab), context_length=8,
                                d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=64))
    checkpoint_path = tmp_path / "model.pt"
    checkpoint = dict(model=model.state_dict(), model_config=asdict(model.config),
                      global_step=12, tokenizer_sha256=hashlib.sha256(tokenizer_path.read_bytes()).hexdigest())
    torch.save(checkpoint, checkpoint_path)
    config = InferenceConfig(checkpoint_path=str(checkpoint_path), tokenizer_path=str(tokenizer_path),
                             device="cpu", max_new_tokens=5, top_k=5, seed=42)
    return config, model, checkpoint


def test_loader_restores_model(inference_files):
    from Step05_inference_pipeline.inference01_loader import load_for_inference
    config, original, checkpoint = inference_files
    model, tokenizer, step = load_for_inference(config)
    assert step == 12 and not model.training
    assert model.config == original.config
    assert next(model.parameters()).device.type == "cpu"
    assert tokenizer.fingerprint == checkpoint["tokenizer_sha256"]
    for k, value in model.state_dict().items():
        assert torch.equal(value, original.state_dict()[k])
    with torch.inference_mode():
        ids = torch.tensor([[256, 65, 66]])
        torch.testing.assert_close(model(ids), original.eval()(ids), rtol=0, atol=0)


@pytest.mark.parametrize("mismatch, message", [
    ("vocab", "词表大小"), ("fingerprint", "Tokenizer 与训练时不一致"),
])
def test_loader_rejects_mismatch(inference_files, mismatch, message):
    from Step05_inference_pipeline.inference01_loader import load_for_inference
    config, _, checkpoint = inference_files
    if mismatch == "vocab":
        checkpoint["model_config"]["vocab_size"] += 1
    else:
        # 同词表大小、不同文件身份，必须被拒绝。
        path = Path(config.tokenizer_path)
        path.write_bytes(path.read_bytes() + b"\n")
    torch.save(checkpoint, config.checkpoint_path)
    with pytest.raises(ValueError, match=message):
        load_for_inference(config)


def test_loader_rejects_invalid_weights(inference_files):
    from Step05_inference_pipeline.inference01_loader import load_for_inference
    config, _, checkpoint = inference_files
    del checkpoint["model"][next(iter(checkpoint["model"]))]
    torch.save(checkpoint, config.checkpoint_path)
    with pytest.raises(RuntimeError):
        load_for_inference(config)


def test_loader_legacy_checkpoint(inference_files):
    from Step05_inference_pipeline.inference00_config import build_model_config
    from Step05_inference_pipeline.inference01_loader import load_for_inference
    config, _, checkpoint = inference_files
    legacy_config = build_model_config(checkpoint["model_config"]["vocab_size"])
    original = GPT(legacy_config)
    torch.save(dict(model=original.state_dict(), global_step=3), config.checkpoint_path)
    model, _, step = load_for_inference(config)
    assert step == 3 and model.config == legacy_config
    for k, value in model.state_dict().items():
        assert torch.equal(value, original.state_dict()[k])


def test_prompt_special_tokens(byte_tokenizer):
    ids, bos, forbidden, eos = generator._prepare_prompt(byte_tokenizer, "<|bos|>你好", False)
    assert bos == "<|bos|>" and ids[0] == 256
    assert byte_tokenizer.decode(ids[1:]) == "<|bos|>你好"
    assert 256 not in ids[1:] and set(forbidden) == {256, 257} and eos is None
    ids, _, forbidden, eos = generator._prepare_prompt(byte_tokenizer, "", True)
    assert ids == [256] and forbidden == [256] and eos == 257


def test_missing_eos(byte_tokenizer):
    from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
    from Step01_tokenizer.tokenizer01_bpe_core import BpeTables
    vocab = dict(byte_tokenizer.vocab)
    del vocab[257]
    tokenizer = ByteLevelBPETokenizer(BpeTables(vocab, {}, {"<|bos|>": 256}))
    with pytest.raises(ValueError, match="has no"):
        generator._prepare_prompt(tokenizer, "abc", True)


@pytest.mark.parametrize("raw, expected", [("你🙂".encode(), "你🙂"), (b"A\xe4\xbd", "A�")])
def test_utf8_streaming_and_final_flush(monkeypatch, byte_tokenizer, raw, expected):
    # 强制每个 Token 仅含一个字节，检查跨 Token 字符及结束时的残缺字节。
    def scripted(*args, **kwargs):
        yield from raw
    monkeypatch.setattr(generator, "stream_token_ids", scripted)
    model = make_model()  # scripted 替代 Token 生成，仅验证文本层。
    chunks = list(generator.stream_text(model, byte_tokenizer, "Hi", include_prompt=False))
    assert "".join(chunks) == expected == generator.generate_text(
        model, byte_tokenizer, "Hi", include_prompt=False)
    assert all(chunks)
    assert "".join(generator.stream_text(model, byte_tokenizer, "Hi", include_prompt=True)) == "Hi" + expected


def test_text_stream_close_propagates(monkeypatch, byte_tokenizer):
    closed = []
    def scripted(*args, **kwargs):
        try:
            yield 65
            yield 66
        finally:
            closed.append(True)
    monkeypatch.setattr(generator, "stream_token_ids", scripted)
    stream = generator.stream_text(make_model(), byte_tokenizer, "Hi")
    assert next(stream) == "A"
    stream.close()
    assert closed == [True]


def test_engine_interfaces_and_reuse(inference_files, monkeypatch):
    from Step05_inference_pipeline import inference04_engine as engine_module
    config, _, _ = inference_files
    real_load = engine_module.load_for_inference
    loads = []
    def record(cfg):
        loads.append(cfg)
        return real_load(cfg)
    monkeypatch.setattr(engine_module, "load_for_inference", record)
    engine = engine_module.InferenceEngine(config)
    prompt = "你好"
    opts = dict(greedy=True, max_new_tokens=5, include_prompt=True)
    expected = engine.generate(prompt, **opts)
    assert "".join(engine.stream(prompt, **opts)) == expected
    assert engine.generate_batch(prompt, num_samples=3, **opts) == [expected] * 3
    assert engine.generate(prompt, use_kv_cache=False, **opts) == expected
    assert engine.generate(prompt, max_new_tokens=0) == prompt
    assert engine.generate(prompt, max_new_tokens=0, include_prompt=False) == ""
    assert engine.generate(prompt) == engine.generate(prompt)
    assert loads == [config] and engine.checkpoint_step == 12


def test_engine_explicit_none_and_false(inference_files, monkeypatch):
    from Step05_inference_pipeline import inference04_engine as engine_module
    config, _, _ = inference_files
    engine = engine_module.InferenceEngine(config)
    def capture(model, tokenizer, **options):
        return options
    monkeypatch.setattr(engine_module, "generate_text", capture)
    defaults = engine.generate("A")
    assert defaults["top_k"] == 5 and defaults["seed"] == 42
    options = engine.generate("A", top_k=None, seed=None, greedy=False,
                              max_new_tokens=0, use_kv_cache=False, include_prompt=False)
    assert options["top_k"] is None and options["seed"] is None
    assert options["max_new_tokens"] == 0
    assert not options["greedy"] and not options["use_kv_cache"] and not options["include_prompt"]


@pytest.mark.parametrize('bad', [float('nan'), float('inf')])
@pytest.mark.parametrize('greedy', [True, False])
def test_stage05_nonfinite_logits(bad, greedy):
    scores = torch.tensor([0., bad, 1.])
    with pytest.raises(ValueError, match='NaN or positive infinity'):
        sample_next_token(scores, greedy=greedy)
    with pytest.raises(ValueError, match='NaN or positive infinity'):
        sample_next_tokens(torch.stack([torch.ones(3), scores]), greedy=greedy)
    assert sample_next_token(scores, greedy=True, forbidden_token_ids=[1]) == 2
    assert sample_next_token(torch.tensor([0., -torch.inf, 1.]), greedy=True) == 2


@pytest.mark.parametrize('bad', [-1, 3, True, 1.5])
def test_stage05_forbidden_index(bad):
    with pytest.raises(ValueError, match='forbidden_token_ids'):
        sample_next_token(torch.ones(3), greedy=True, forbidden_token_ids=[bad])


@pytest.mark.parametrize('options', [dict(temperature=float('nan')), dict(temperature=float('inf')),
                                     dict(temperature=True), dict(top_k=True), dict(top_k=1.5)])
def test_stage05_sampling_invalid_numeric(options):
    with pytest.raises(ValueError):
        sample_next_token(torch.ones(3), **options)


@pytest.mark.parametrize('top_k', [None, 2])
def test_stage05_extreme_temperature(top_k):
    for t in (1e-40, 1e-320):
        assert sample_next_token(torch.tensor([0., 1., 2.]), temperature=t, top_k=top_k) == 2
        assert sample_next_tokens(torch.tensor([[0., 1., 2.], [-2., -1., -3.]]),
                                  temperature=t, top_k=top_k) == [2, 1]


@pytest.mark.parametrize('fn, shape', [(sample_next_token, (1, 3)), (sample_next_tokens, (3,)),
                                      (sample_next_tokens, (0, 3)), (sample_next_token, (0,))])
def test_stage05_sampling_shape(fn, shape):
    with pytest.raises(ValueError):
        fn(torch.empty(shape))


@pytest.mark.parametrize('prompt, options, message', [
    ([1.8, 2], {}, 'prompt token ID'), ([True], {}, 'prompt token ID'),
    ([-1], {}, 'prompt token ID'), ([32], {}, 'prompt token ID'),
    ([-1] + [1]*9, {}, 'prompt token ID'),
    ([1], {'num_samples': True}, 'num_samples'), ([1], {'num_samples': 1.5}, 'num_samples'),
    ([1], {'max_new_tokens': True}, 'max_new_tokens'), ([1], {'max_new_tokens': 1.5}, 'max_new_tokens'),
    ([1], {'eos_token_id': -1}, 'eos_token_id'), ([1], {'eos_token_id': 32}, 'eos_token_id'),
])
def test_stage05_generation_input_validation(monkeypatch, prompt, options, message):
    model = make_model()
    monkeypatch.setattr(model, 'forward', lambda *a, **k: pytest.fail('invalid input reached forward'))
    with pytest.raises(ValueError, match=message):
        generate_batch_token_ids(model, prompt, **options)


@pytest.mark.parametrize('binding', ['training', 'sft', 'unbound'])
def test_stage05_loader_tokenizer_binding(inference_files, binding):
    from Step05_inference_pipeline.inference01_loader import load_for_inference
    config, _, checkpoint = inference_files
    checkpoint.pop('tokenizer_sha256')
    if binding == 'training':
        checkpoint['training_config'] = {'tokenizer_path': '/original/tokenizer.json'}
    elif binding == 'sft':
        checkpoint['task_identity'] = {'stage': 'sft'}
    else:
        checkpoint['training_config'] = {'tokenizer_path': None}
    torch.save(checkpoint, config.checkpoint_path)
    if binding == 'unbound':
        assert load_for_inference(config)[2] == checkpoint['global_step']
    else:
        with pytest.raises(ValueError, match='Tokenizer'):
            load_for_inference(config)


def test_stage05_loader_tied_weight_conflict(inference_files):
    from Step05_inference_pipeline.inference01_loader import load_for_inference
    config, _, checkpoint = inference_files
    checkpoint['model']['lm_head.weight'] = checkpoint['model']['embedding.embedding.weight'].clone() + 1
    torch.save(checkpoint, config.checkpoint_path)
    with pytest.raises(ValueError, match='tied weights'):
        load_for_inference(config)


@pytest.mark.parametrize('include_prompt', [False, True])
def test_stage05_native_batch_decode(inference_files, monkeypatch, include_prompt):
    from Step05_inference_pipeline.inference01_loader import load_for_inference
    config, _, _ = inference_files
    model, tokenizer, _ = load_for_inference(config)
    calls = []
    original = tokenizer.decode_batch
    def traced(rows):
        calls.append(rows)
        return original(rows)
    monkeypatch.setattr(tokenizer, 'decode_batch', traced)
    opts = dict(max_new_tokens=5, seed=43, top_k=5, include_prompt=include_prompt)
    single = generator.generate_text(model, tokenizer, '你🙂', **opts)
    assert generator.generate_batch_text(model, tokenizer, '你🙂', num_samples=1, **opts) == [single]
    assert not calls
    batch = generator.generate_batch_text(model, tokenizer, '你🙂', num_samples=3, **opts)
    assert len(calls) == 1 and batch == [tokenizer.decode(row) for row in calls[0]]


def test_stage05_legacy_text_adapter():
    class Legacy:
        special_token_to_id = {}
        def encode(self, text, prepend=None): return [1, 2]
        def decode(self, ids): return ','.join(map(str, ids))
    assert generator.generate_batch_text(make_model(), Legacy(), 'x', num_samples=3,
                                         max_new_tokens=0) == ['1,2']*3


def test_stage05_direct_prefill_decode_validation(monkeypatch):
    model = make_model()
    monkeypatch.setattr(model, 'forward', lambda *a, **k: pytest.fail('invalid input reached forward'))
    with pytest.raises(ValueError, match='prompt token ID'):
        generator.prefill(model, [1.8])
    for bad in (True, [1.8], [-1], [32], [], 1.8):
        with pytest.raises(ValueError, match='decode'):
            generator.decode(model, bad, [])
