"""推理的缓存、采样、文件身份和文本流。"""
from dataclasses import replace

import pytest
import torch

from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
from Step01_tokenizer.tokenizer03_train_bpe import train_bpe
from Step03_model.model00_configure.model00_config import BaseModelConfig
from Step03_model.model01_components.component06_kv_cache import KVCache
from Step03_model.model03_GPT_model.gpt_model import GPT
from Step04_training_pipeline.pipeline05_checkpoint import save_checkpoint
from Step05_inference_pipeline import inference03_generator as generator
from Step05_inference_pipeline.inference00_config import InferenceConfig
from Step05_inference_pipeline.inference01_loader import load_for_inference
from Step05_inference_pipeline.inference02_sampling import sample_next_tokens
from Step05_inference_pipeline.inference04_engine import InferenceEngine


def make_model(vocab_size=32):
    torch.manual_seed(42)
    return GPT(BaseModelConfig(vocab_size=vocab_size, context_length=16, d_model=32,
                               n_layers=2, n_heads=4, n_kv_heads=2, d_ff=64)).eval()


@pytest.fixture
def inference_files(tmp_path):
    tables = train_bpe(["hello world", "你好，世界"], vocab_size=272)
    tokenizer = ByteLevelBPETokenizer(tables.vocab, tables.special_token_to_id)
    token_path = tmp_path / "tokenizer.json"
    tokenizer.save(token_path)
    model = make_model(tables.vocab_size)
    checkpoint = tmp_path / "model.pt"
    save_checkpoint(checkpoint, model, {}, 12, tokenizer_sha256=tokenizer.fingerprint)
    return InferenceConfig(str(checkpoint), str(token_path), device="cpu", max_new_tokens=5), model


def test_stop_at_next_document_for_all_text_entrypoints(inference_files):
    config, _ = inference_files
    engine = InferenceEngine(replace(config, stop_at_eos=True, greedy=True, max_new_tokens=3))
    bos = engine.tokenizer.encode_special("<|bos|>")

    def force_boundary(model, args, logits):
        scores = torch.zeros_like(logits)
        scores[..., ord("!")] = 1
        if args[0].shape[1] == 1:
            scores[..., bos] = 2
        return scores

    with engine.model.register_forward_hook(force_boundary):
        assert engine.generate("Prompt") == "Prompt!"
        assert "".join(engine.stream("Prompt")) == "!"
        assert engine.generate_batch("Prompt", 2) == ["Prompt!", "Prompt!"]
        assert engine.generate("Prompt", stop_at_eos=False, include_prompt=False) == "!!!"


def test_load_restores_model(inference_files):
    config, original = inference_files
    model, tokenizer, step = load_for_inference(config)
    assert step == 12 and not model.training
    assert model.config == original.config
    assert len(tokenizer.vocab) == model.config.vocab_size
    assert model.embedding is model.lm_head.weight
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, original.state_dict()[name], rtol=0, atol=0)


@pytest.mark.parametrize(("key", "value", "match"), [
    ("format", None, "format"), ("tokenizer_sha256", None, "Tokenizer"),
    ("tokenizer_sha256", "different", "Tokenizer"),
])
def test_load_rejects_identity(inference_files, key, value, match):
    config, _ = inference_files
    saved = torch.load(config.checkpoint_path, weights_only=True)
    saved[key] = value
    torch.save(saved, config.checkpoint_path)
    with pytest.raises(ValueError, match=match):
        load_for_inference(config)


def test_load_rejects_conflicting_tied_weights(inference_files):
    config, _ = inference_files
    saved = torch.load(config.checkpoint_path, weights_only=True)
    saved["model"]["lm_head.weight"] = saved["model"]["embedding"] + 1
    torch.save(saved, config.checkpoint_path)
    with pytest.raises(ValueError, match="tied weights disagree"):
        load_for_inference(config)


def test_sampling_matches_torch_reference():
    logits = torch.tensor([[0., 1., 3., 2.]])
    original = logits.clone()
    rng = torch.Generator().manual_seed(7)
    expected_rng = torch.Generator().manual_seed(7)
    probs = torch.softmax(torch.tensor([3., 2.]) / .8, dim=0)
    for _ in range(20):
        expected = [2, 3][torch.multinomial(probs, 1, generator=expected_rng).item()]
        assert sample_next_tokens(logits, False, .8, 2, (), rng) == [expected]
    assert torch.equal(logits, original)
    assert sample_next_tokens(logits, True, 1., None, (2,), None) == [3]
    assert sample_next_tokens(logits, False, 1e-320, None, (), rng) == [2]
    with pytest.raises(ValueError, match="没有可供采样"):
        sample_next_tokens(logits, True, 1., None, (0, 1, 2, 3), None)


def test_prefill_and_decode_match_full_forward():
    model = make_model()
    caches = [KVCache(16) for _ in model.blocks]
    with torch.inference_mode():
        logits = generator.prefill(model, [1, 2, 3], caches)
        torch.testing.assert_close(logits, model(torch.tensor([[1, 2, 3]]))[0, -1])
        logits = generator.decode(model, 4, caches)
        torch.testing.assert_close(logits, model(torch.tensor([[1, 2, 3, 4]]))[0, -1])
        assert all(cache.length == 4 for cache in caches)


def test_batch_stream_and_request_seed():
    model = make_model()
    options = dict(max_new_tokens=4, greedy=True)
    ids = [1, 2, 3]
    full, generated = generator.generate_token_ids(model, ids, **options)
    assert full == ids + generated and len(generated) == 4
    assert list(generator.stream_token_ids(model, ids, **options)) == generated
    assert generator.generate_batch_token_ids(model, ids, 3, **options) == ([full]*3, [generated]*3)
    before = torch.get_rng_state().clone()
    options = dict(max_new_tokens=4, seed=10, top_k=3)
    first = generator.generate_batch_token_ids(model, ids, 3, **options)
    assert generator.generate_batch_token_ids(model, ids, 3, **options) == first
    assert torch.equal(torch.get_rng_state(), before)


def test_batch_early_stop_keeps_rows_independent(monkeypatch):
    choices = iter(([3, 1], [4], [3]))
    monkeypatch.setattr(generator, "sample_next_tokens", lambda *args: next(choices))
    model = make_model()
    called = []
    result = list(generator.stream_batch_token_ids(
        model, [1, 2], num_samples=2, max_new_tokens=5, eos_token_id=3,
        on_sample=lambda row, token: called.append((row, token)),
    ))
    assert result == [[None, 1], [None, 4]]
    assert called == [(0, 3), (1, 1), (1, 4), (1, 3)]


@pytest.mark.parametrize(("ids", "options", "match"), [
    ([], {}, "at least one"), ([0]*13, {"max_new_tokens": 4}, "exceeds context"),
    ([32], {"max_new_tokens": 1}, "outside"), ([0], {"max_new_tokens": -1}, "max_new_tokens"),
    ([0], {"max_new_tokens": 1, "temperature": 0}, "temperature"),
    ([0], {"max_new_tokens": 1, "eos_token_id": 1, "forbidden_token_ids": (1,)}, "cannot be forbidden"),
])
def test_generation_rejects_invalid_input(ids, options, match):
    with pytest.raises(ValueError, match=match):
        list(generator.stream_batch_token_ids(make_model(), ids, **options))


def test_zero_budget_avoids_forward(monkeypatch):
    model = make_model()
    monkeypatch.setattr(model, "forward", lambda *args, **kw: pytest.fail("Unexpected model call"))
    assert generator.generate_batch_token_ids(model, [1, 2], 3, max_new_tokens=0) == (
        [[1, 2]]*3, [[], [], []],
    )


def test_stream_flushes_multibyte_utf8_and_closes(inference_files):
    config, _ = inference_files
    _, tokenizer, _ = load_for_inference(config)
    raw = "你🙂".encode() + b"\xe4\xbd"
    closed = []

    def tokens():
        try:
            yield from raw
        finally:
            closed.append(True)

    assert "".join(generator.decode_text(tokenizer, tokens())) == raw.decode(errors="replace")
    with pytest.raises(generator.GenerationCancelled):
        state = {"cancelled": False}
        stream = generator.decode_text(tokenizer, tokens(), cancel_check=lambda: state["cancelled"])
        assert next(stream) == "你"
        state["cancelled"] = True
        next(stream)
    assert len(closed) == 2


def test_engine_reuses_same_path_for_single_stream_and_batch(inference_files):
    config, _ = inference_files
    engine = InferenceEngine(replace(config, top_k=1))
    prompt = "你a"
    options = dict(greedy=True, include_prompt=True, top_k=None)
    text = engine.generate(prompt, **options)
    assert text.startswith(prompt)
    assert "".join(engine.stream(prompt, **options)) == text
    assert engine.generate_batch(prompt, 3, **options) == [text]*3
    assert engine.generate("<|bos|>", max_new_tokens=0) == "<|bos|>"


@pytest.mark.parametrize("use_kv_cache", [True, False])
def test_base_sliding_window_matches_recomputed_logits(use_kv_cache):
    model = make_model()
    prompt = list(range(1, 16))
    expected = prompt.copy()
    with torch.inference_mode():
        for _ in range(4):
            window = torch.tensor([expected[-model.config.context_length:]])
            expected.append(model(window)[0, -1].argmax().item())
    full, generated = generator.generate_token_ids(
        model, prompt, max_new_tokens=4, greedy=True, use_kv_cache=use_kv_cache, allow_sliding_window=True,
    )
    assert full == expected
    assert generated == expected[len(prompt):]
