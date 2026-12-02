"""从共同 Prompt 开始，用静态 KV Cache 自回归生成。"""
import codecs
from collections import deque
from contextlib import closing
from itertools import chain

import torch

from Step03_model.model01_components.component06_kv_cache import KVCache
from .inference00_config import validate_generation_options
from .inference02_sampling import sample_next_tokens


class GenerationCancelled(RuntimeError):
    """Cooperative request cancellation."""


def check_cancel(cancel_check):
    if cancel_check is not None and cancel_check():
        raise GenerationCancelled("Generation cancelled")


def _last_logits(model, rows, caches):
    device = next(model.parameters()).device
    ids = torch.tensor(rows, dtype=torch.long, device=device)
    return model(ids, kv_cache=caches)[:, -1, :]


@torch.inference_mode()
def prefill(model, prompt_ids, kv_cache=None):
    return _last_logits(model, [prompt_ids], kv_cache)[0]


@torch.inference_mode()
def decode(model, token_ids, kv_cache):
    if isinstance(token_ids, int):
        return _last_logits(model, [[token_ids]], kv_cache)[0]
    return _last_logits(model, [[token] for token in token_ids], kv_cache)


@torch.inference_mode()
def stream_batch_token_ids(
    model, token_ids, *, num_samples=1, max_new_tokens=100, greedy=False,
    temperature=1.0, top_k=None, forbidden_token_ids=(), eos_token_id=None, seed=None,
    use_kv_cache=True, allow_sliding_window=False, cancel_check=None, on_sample=None,
):
    """每次输出一列 Token。已经停止的样本在该列为 None。"""
    check_cancel(cancel_check)
    validate_generation_options(max_new_tokens, greedy, temperature, top_k, seed)
    if type(num_samples) is not int or num_samples < 1:
        raise ValueError("num_samples must be a positive integer")
    if not token_ids:
        raise ValueError("Prompt must contain at least one token")
    context_length = model.config.context_length
    if type(use_kv_cache) is not bool or type(allow_sliding_window) is not bool:
        raise ValueError("Cache and sliding window options must be boolean.")
    over_budget = len(token_ids) + max_new_tokens > context_length
    if over_budget and not allow_sliding_window:
        raise ValueError("Prompt + max_new_tokens exceeds context")
    checked = chain(token_ids, forbidden_token_ids or (), () if eos_token_id is None else (eos_token_id,))
    if any(type(token) is not int or not 0 <= token < model.config.vocab_size for token in checked):
        raise ValueError("Token ID outside the model vocabulary")
    if eos_token_id is not None and eos_token_id in (forbidden_token_ids or ()):
        raise ValueError("The stop token cannot be forbidden")
    if max_new_tokens == 0:
        return

    model.eval()
    rng = None
    if not greedy:
        rng = torch.Generator(device=next(model.parameters()).device)
        rng.seed() if seed is None else rng.manual_seed(seed)

    prompt_window = token_ids[-context_length:]
    caches = None
    if use_kv_cache and len(prompt_window) < context_length:
        caches = [KVCache(context_length) for _ in range(model.config.n_layers)]
    history = [deque(prompt_window, maxlen=context_length) for _ in range(num_samples)] if (
        caches is None or over_budget
    ) else None
    check_cancel(cancel_check)
    logits = prefill(model, prompt_window, caches).unsqueeze(0).expand(num_samples, -1)
    active = list(range(num_samples))
    for step in range(max_new_tokens):
        check_cancel(cancel_check)
        scores = logits if len(active) == num_samples else logits[active]
        sampled = sample_next_tokens(scores, greedy, temperature, top_k, forbidden_token_ids, rng)
        check_cancel(cancel_check)
        column = [None] * num_samples
        for row, token in zip(active, sampled):
            if on_sample is not None:
                on_sample(row, token)
            if token != eos_token_id:
                column[row] = token
        active = [row for row in active if column[row] is not None]
        if not active:
            break
        yield column

        check_cancel(cancel_check)
        if step + 1 == max_new_tokens:
            break
        # 已停止的行只用 EOS 占位，不再参与采样。
        next_ids = [eos_token_id if token is None else token for token in column]
        if history is not None:
            for row, token in zip(history, next_ids, strict=True):
                row.append(token)

        if caches is not None and len(token_ids) + step + 1 <= context_length:
            if step == 0 and num_samples > 1:
                for cache in caches:
                    cache.replicate(num_samples)
            logits = decode(model, next_ids, caches)
        else:
            caches = None
            logits = _last_logits(model, [list(row) for row in history], None)


def stream_token_ids(model, token_ids, **options):
    with closing(stream_batch_token_ids(model, token_ids, **options)) as columns:
        for column in columns:
            yield column[0]


def generate_batch_token_ids(model, token_ids, num_samples=1, **options):
    generated = [[] for _ in range(num_samples)]
    for column in stream_batch_token_ids(model, token_ids, num_samples=num_samples, **options):
        for row, token in zip(generated, column):
            if token is not None:
                row.append(token)
    return [list(token_ids) + row for row in generated], generated


def generate_token_ids(model, token_ids, **options):
    generated = list(stream_token_ids(model, token_ids, **options))
    return list(token_ids) + generated, generated


def _prepare_prompt(tokenizer, prompt, stop_at_eos):
    bos = tokenizer.encode_special("<|bos|>")
    prompt_ids = [bos, *tokenizer.encode_ordinary(prompt)]
    # Base 用 BOS 标记下一篇文档的开始。
    stop = bos if stop_at_eos else None
    forbidden = tuple(token for token in tokenizer.special_token_to_id.values() if token != stop)
    return prompt_ids, dict(eos_token_id=stop, forbidden_token_ids=forbidden)


def decode_text(tokenizer, tokens, *, prefix=(), cancel_check=None):
    """一次解码整个 Token 流。关闭或取消时不刷新残缺的 UTF-8 字节。"""
    def token_bytes():
        with closing(tokens):
            for token in chain(prefix, tokens):
                check_cancel(cancel_check)
                yield tokenizer.decode_single_token_bytes(token)
            check_cancel(cancel_check)

    with closing(token_bytes()) as source:
        yield from codecs.iterdecode(source, "utf-8", errors="replace")


def stream_text(model, tokenizer, prompt, *, stop_at_eos=False, include_prompt=False, **options):
    ids, controls = _prepare_prompt(tokenizer, prompt, stop_at_eos)
    options.setdefault("allow_sliding_window", True)
    tokens = stream_token_ids(model, ids, **controls, **options)
    yield from decode_text(tokenizer, tokens, prefix=ids[1:] if include_prompt else ())


def generate_text(model, tokenizer, prompt, *, include_prompt=True, **options):
    return "".join(stream_text(model, tokenizer, prompt, include_prompt=include_prompt, **options))


def generate_batch_text(model, tokenizer, prompt, *, num_samples=1, stop_at_eos=False, include_prompt=True, **options):
    ids, controls = _prepare_prompt(tokenizer, prompt, stop_at_eos)
    options.setdefault("allow_sliding_window", True)
    full, generated = generate_batch_token_ids(model, ids, num_samples=num_samples, **controls, **options)
    return tokenizer.decode_batch([row[1:] for row in full] if include_prompt else generated)
