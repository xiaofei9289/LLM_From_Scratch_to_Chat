"""统一流式自回归生成：支持 Static KV Cache 和 UTF-8 增量解码。"""

import codecs
from collections.abc import Iterator, Callable
from contextlib import closing
from numbers import Integral

import torch

from .inference02_sampling import sample_next_tokens, _validate_token_id
from Step03_model.model01_components.component06_kv_cache import KVCache


class GenerationCancelled(RuntimeError):
    """Cooperative request cancellation; not a normal completion."""


def check_cancel(cancel_check):
    if cancel_check is not None and cancel_check():
        raise GenerationCancelled("Generation cancelled")


def _validate_count(value, minimum, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _forward_batch_last_logits(
    model,
    token_rows: list[list[int]],
    kv_cache: list[KVCache] | None = None,
) -> torch.Tensor:
    """输入 [B, T]，返回每个样本最后一个位置的 Logits [B, V]。"""
    device = next(model.parameters()).device
    input_ids = torch.tensor(token_rows, dtype=torch.long, device=device)
    if kv_cache is None:
        return model(input_ids)[:, -1, :]
    return model(input_ids, kv_cache=kv_cache)[:, -1, :]


@torch.inference_mode()
def prefill(
    model,
    prompt_ids: list[int],
    kv_cache: list[KVCache] | None = None,
) -> torch.Tensor:
    """单次 Prompt Forward，填充空 Cache，返回 [V]。"""
    if not prompt_ids:
        raise ValueError("Input must contain at least one token (e.g. BOS).")
    for token in prompt_ids:
        _validate_token_id(token, model.config.vocab_size, "prompt token ID")
    return _forward_batch_last_logits(model, [prompt_ids], kv_cache)[0]


@torch.inference_mode()
def decode(
    model,
    token_id: int | list[int],
    kv_cache: list[KVCache],
) -> torch.Tensor:
    """单 Token 返回 [V]；一列 Batch Token 返回 [B, V]。"""
    if isinstance(token_id, Integral):
        _validate_token_id(token_id, model.config.vocab_size, "decode token ID")
        return _forward_batch_last_logits(model, [[token_id]], kv_cache)[0]
    if not isinstance(token_id, list) or not token_id:
        raise ValueError("decode requires a token ID or a non-empty list")
    for token in token_id:
        _validate_token_id(token, model.config.vocab_size, "decode token ID")
    return _forward_batch_last_logits(model, [[i] for i in token_id], kv_cache)


@torch.inference_mode()
def stream_batch_token_ids(
    model,
    token_ids: list[int],
    num_samples: int = 1,
    max_new_tokens: int = 100,
    greedy: bool = False,
    temperature: float = 1.0,
    top_k: int | None = None,
    forbidden_token_ids: list[int] | None = None,
    eos_token_id: int | None = None,
    seed: int | None = None,
    use_kv_cache: bool = True,
    *, cancel_check: Callable[[], bool] | None = None,
    on_sample: Callable[[int, int], None] | None = None,
) -> Iterator[list[int | None]]:
    """同一 Prompt 的多样本流式生成；每轮输出一列 Token，None 表示该行已结束。"""
    check_cancel(cancel_check)
    if not token_ids:
        raise ValueError("Input must contain at least one token (e.g. BOS).")
    _validate_count(num_samples, 1, "num_samples")
    _validate_count(max_new_tokens, 0, "max_new_tokens")
    for token in token_ids:
        _validate_token_id(token, model.config.vocab_size, "prompt token ID")
    if eos_token_id is not None:
        _validate_token_id(eos_token_id, model.config.vocab_size, "eos_token_id")
    if max_new_tokens == 0:
        return

    device = next(model.parameters()).device
    context_length = model.config.context_length
    model.eval()

    # 一个 Batch Task 使用一个独立 RNG。
    rng = None
    if not greedy:
        rng = torch.Generator(device=device)
        if seed is None:
            rng.seed()
        else:
            rng.manual_seed(seed)

    # Fixed Batch：模型输入行始终等长。结束行使用 EOS 占位，不对外输出。
    rows = [list(token_ids) for _ in range(num_samples)]
    finished = [False] * num_samples
    kv_cache = None
    if use_kv_cache and len(token_ids) <= context_length:
        kv_cache = [KVCache(context_length) for _ in range(model.config.n_layers)]

    # 1. Single Prefill：只计算一次共同的 Prompt。
    check_cancel(cancel_check)
    logits = prefill(model, token_ids[-context_length:], kv_cache)
    logits = logits.unsqueeze(0).expand(num_samples, -1)

    # 2. 唯一的 Generation Loop：单样本也是 B=1 的 Batch。
    for step in range(max_new_tokens):
        check_cancel(cancel_check)
        active = [i for i in range(num_samples) if not finished[i]]
        # 只采样尚未结束的行，不为已结束的样本消耗随机数。
        active_logits = logits if len(active) == num_samples else logits[active]
        sampled = sample_next_tokens(
            active_logits, greedy=greedy, temperature=temperature,
            top_k=top_k, forbidden_token_ids=forbidden_token_ids, rng=rng,
        )

        column = [None] * num_samples
        check_cancel(cancel_check)
        for i, token in zip(active, sampled):
            if on_sample is not None:
                on_sample(i, token)
            if token == eos_token_id:
                finished[i] = True
            else:
                column[i] = token

        if all(finished):
            break

        # 真实输出与模型占位输入分开，保持所有 Cache 位置同步。
        next_ids = [token if token is not None else eos_token_id for token in column]
        for row, token in zip(rows, next_ids):
            row.append(token)
        yield column

        check_cancel(cancel_check)
        if step + 1 == max_new_tokens:
            break

        # 3. Batch Decode；窗口溢出后恢复原有完整窗口 Forward。
        if len(rows[0]) > context_length:
            kv_cache = None
        if kv_cache is not None:
            # 首次 Batch Decode 前复制 Cache；如果已经停止或溢出则无需复制。
            if step == 0 and num_samples > 1:
                for cache in kv_cache:
                    cache.replicate(num_samples)
            logits = decode(model, next_ids, kv_cache)
        else:
            contexts = [row[-context_length:] for row in rows]
            logits = _forward_batch_last_logits(model, contexts)


def stream_token_ids(
    model,
    token_ids: list[int],
    max_new_tokens: int = 100,
    greedy: bool = False,
    temperature: float = 1.0,
    top_k: int | None = None,
    forbidden_token_ids: list[int] | None = None,
    eos_token_id: int | None = None,
    seed: int | None = None,
    use_kv_cache: bool = True,
    *, cancel_check: Callable[[], bool] | None = None,
    on_sample: Callable[[int, int], None] | None = None,
) -> Iterator[int]:
    """保留单样本 Streaming 接口，复用 B=1 的底层生成循环。"""
    with closing(stream_batch_token_ids(
        model, token_ids, num_samples=1, max_new_tokens=max_new_tokens,
        greedy=greedy, temperature=temperature, top_k=top_k,
        forbidden_token_ids=forbidden_token_ids, eos_token_id=eos_token_id,
        seed=seed, use_kv_cache=use_kv_cache,
        cancel_check=cancel_check, on_sample=on_sample,
    )) as columns:
        for column in columns:
            yield column[0]


def generate_batch_token_ids(
    model,
    token_ids: list[int],
    num_samples: int = 1,
    max_new_tokens: int = 100,
    greedy: bool = False,
    temperature: float = 1.0,
    top_k: int | None = None,
    forbidden_token_ids: list[int] | None = None,
    eos_token_id: int | None = None,
    seed: int | None = None,
    use_kv_cache: bool = True,
) -> tuple[list[list[int]], list[list[int]]]:
    """收集批量流式输出，返回各行完整序列和新生成序列。"""
    _validate_count(num_samples, 1, "num_samples")
    prompt_ids = list(token_ids)
    generated = [[] for _ in range(num_samples)]
    for column in stream_batch_token_ids(
        model, prompt_ids, num_samples, max_new_tokens, greedy, temperature,
        top_k, forbidden_token_ids, eos_token_id, seed, use_kv_cache,
    ):
        for row, token in zip(generated, column):
            if token is not None:
                row.append(token)
    return [prompt_ids + row for row in generated], generated


def generate_token_ids(
    model,
    token_ids: list[int],
    max_new_tokens: int = 100,
    greedy: bool = False,
    temperature: float = 1.0,
    top_k: int | None = None,
    forbidden_token_ids: list[int] | None = None,
    eos_token_id: int | None = None,
    seed: int | None = None,
    use_kv_cache: bool = True,
) -> tuple[list[int], list[int]]:
    """收集同一流式生成器的结果，保留原有返回接口。"""
    prompt_ids = list(token_ids)
    generated_ids = list(stream_token_ids(
        model=model,
        token_ids=prompt_ids,
        max_new_tokens=max_new_tokens,
        greedy=greedy,
        temperature=temperature,
        top_k=top_k,
        forbidden_token_ids=forbidden_token_ids,
        eos_token_id=eos_token_id,
        seed=seed,
        use_kv_cache=use_kv_cache,
    ))
    return prompt_ids + generated_ids, generated_ids


def _prepare_prompt(tokenizer, prompt: str, stop_at_eos: bool):
    """统一 Prompt 编码及特殊 Token 处理，供两种文本接口复用。"""
    # 与训练阶段一致：Prompt 前添加 BOS
    bos_token = "<|bos|>" if "<|bos|>" in tokenizer.special_token_to_id else None
    token_ids = tokenizer.encode(prompt, prepend=bos_token)

    # 默认禁止输出所有特殊 Token；启用 EOS 时允许其作为停止符
    special_ids = tokenizer.special_token_to_id
    eos_token_id = special_ids.get("<|eos|>") if stop_at_eos else None
    if stop_at_eos and eos_token_id is None:
        raise ValueError("Tokenizer has no <|eos|> token.")

    forbidden_ids = [token_id for token_id in special_ids.values() if token_id != eos_token_id]

    return token_ids, bos_token, forbidden_ids, eos_token_id


def generate_text(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 100,
    greedy: bool = False,
    temperature: float = 1.0,
    top_k: int | None = None,
    stop_at_eos: bool = False,
    seed: int | None = None,
    include_prompt: bool = True,
    use_kv_cache: bool = True,
) -> str:
    """生成文本；默认返回完整续写，include_prompt=False 时仅返回新内容。"""

    return generate_batch_text(
        model, tokenizer, prompt, num_samples=1, max_new_tokens=max_new_tokens,
        greedy=greedy, temperature=temperature, top_k=top_k,
        stop_at_eos=stop_at_eos, seed=seed, include_prompt=include_prompt,
        use_kv_cache=use_kv_cache,
    )[0]


def generate_batch_text(
    model,
    tokenizer,
    prompt: str,
    num_samples: int = 1,
    max_new_tokens: int = 100,
    greedy: bool = False,
    temperature: float = 1.0,
    top_k: int | None = None,
    stop_at_eos: bool = False,
    seed: int | None = None,
    include_prompt: bool = True,
    use_kv_cache: bool = True,
) -> list[str]:
    """同一 Prompt 并行生成多个回答；不支持不同 Prompt 的混合 Batch。"""
    token_ids, bos_token, forbidden_ids, eos_token_id = _prepare_prompt(
        tokenizer, prompt, stop_at_eos
    )
    _validate_count(num_samples, 1, "num_samples")
    options = dict(max_new_tokens=max_new_tokens, greedy=greedy, temperature=temperature,
                   top_k=top_k, forbidden_token_ids=forbidden_ids,
                   eos_token_id=eos_token_id, seed=seed, use_kv_cache=use_kv_cache)
    start = 1 if bos_token is not None else 0
    if num_samples == 1:
        output, generated = generate_token_ids(model, token_ids, **options)
        return [tokenizer.decode(output[start:] if include_prompt else generated)]
    output_ids, generated_ids = generate_batch_token_ids(
        model, token_ids, num_samples=num_samples, **options,
    )
    rows = [row[start:] for row in output_ids] if include_prompt else generated_ids
    # 真实 ByteLevelBPETokenizer 使用 tiktoken 原生接口；兼容旧的轻量 tokenizer adapter。
    decode_batch = getattr(tokenizer, "decode_batch", None)
    if callable(decode_batch):
        return decode_batch(rows)
    return [tokenizer.decode(row) for row in rows]


def stream_text(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 100,
    greedy: bool = False,
    temperature: float = 1.0,
    top_k: int | None = None,
    stop_at_eos: bool = False,
    seed: int | None = None,
    include_prompt: bool = False,
    use_kv_cache: bool = True,
) -> Iterator[str]:
    """逐步返回有效 UTF-8 文本片段，默认只输出新生成内容。"""
    token_ids, bos_token, forbidden_ids, eos_token_id = _prepare_prompt(
        tokenizer, prompt, stop_at_eos
    )
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    # closing 保证调用者提前关闭文本流时，底层 Token 流也被关闭。
    with closing(stream_token_ids(
        model=model,
        token_ids=token_ids,
        max_new_tokens=max_new_tokens,
        greedy=greedy,
        temperature=temperature,
        top_k=top_k,
        forbidden_token_ids=forbidden_ids,
        eos_token_id=eos_token_id,
        seed=seed,
        use_kv_cache=use_kv_cache,
    )) as tokens:
        # 可选输出原始 Prompt，不包含自动添加的 BOS。
        if include_prompt:
            prompt_ids = token_ids[1:] if bos_token is not None else token_ids
            prompt_bytes = b"".join(
                tokenizer.decode_single_token_bytes(i) for i in prompt_ids
            )
            text = decoder.decode(prompt_bytes, final=False)
            if text:
                yield text

        # 一个 Token 不一定是一个完整字符，交由增量解码器缓冲。
        for token_id in tokens:
            text = decoder.decode(
                tokenizer.decode_single_token_bytes(token_id), final=False
            )
            if text:
                yield text

        # 正常结束时刷新剩余字节，与普通 decode 的 replace 行为一致。
        text = decoder.decode(b"", final=True)
        if text:
            yield text
