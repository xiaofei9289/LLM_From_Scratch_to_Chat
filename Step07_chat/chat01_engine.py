"""独立对话接口：共享训练模板及 Step05 Token Generator。"""
import codecs
import math
from contextlib import closing
from dataclasses import dataclass
from types import MappingProxyType
from collections.abc import Mapping
import time

from Step05_inference_pipeline.inference03_generator import generate_token_ids, stream_token_ids, check_cancel
from Step06_post_training.post02_chat_template import TEMPLATE_VERSION
from .chat04_context import prepare_chat_context


@dataclass(frozen=True)
class PreparedChat:
    prompt_ids: tuple[int, ...]
    options: Mapping
    dropped_turns: int


@dataclass
class GenerationMetadata:
    # completion_tokens includes a sampled assistant_end; visible text excludes it.
    prompt_tokens: int = 0
    completion_tokens: int = 0
    stop_token_sampled: bool = False
    dropped_turns: int = 0
    finish_reason: str | None = None
    generation_seconds: float = 0.0


def validate_generation_options(budget, greedy, temperature, top_k, seed, use_kv_cache=True):
    """共享 Chat/CLI 的模型无关参数检查；Context 另行验证实际预算。"""
    if type(budget) is not int or budget <= 0:
        raise ValueError("max_new_tokens must be a positive integer")
    if type(greedy) is not bool:
        raise ValueError("greedy must be bool")
    try:
        valid_temperature = (type(temperature) in (int, float)
                             and math.isfinite(temperature) and temperature > 0)
    except OverflowError:
        valid_temperature = False
    if not valid_temperature:
        raise ValueError("temperature must be finite and > 0")
    if top_k is not None and (type(top_k) is not int or top_k < 1):
        raise ValueError("top_k must be >= 1 or None")
    if seed is not None and (type(seed) is not int or not -(2**63) <= seed < 2**64):
        raise ValueError("seed must be a valid integer or None")
    if type(use_kv_cache) is not bool:
        raise ValueError("use_kv_cache must be bool")


def _generation_inputs(prepared):
    options = dict(prepared.options)
    options["forbidden_token_ids"] = list(options["forbidden_token_ids"])
    return list(prepared.prompt_ids), options


class ChatEngine:
    def __init__(self, config):
        from Step05_inference_pipeline.inference01_loader import load_for_inference
        self.config = config
        self.model, self.tokenizer, self.checkpoint_step = load_for_inference(
            config, require_sft_template=TEMPLATE_VERSION)

    def prepare_chat(self, messages, max_new_tokens=None, *, greedy=None, temperature=None,
                 top_k=..., seed=..., trim_history=True):
        # Ellipsis 表示继承默认配置；显式 None 表示关闭 Top-K / 随机 seed。
        budget = self.config.max_new_tokens if max_new_tokens is None else max_new_tokens
        greedy = self.config.greedy if greedy is None else greedy
        temperature = self.config.temperature if temperature is None else temperature
        top_k = self.config.top_k if top_k is ... else top_k
        seed = self.config.seed if seed is ... else seed
        validate_generation_options(budget, greedy, temperature, top_k, seed, self.config.use_kv_cache)
        ids, dropped = prepare_chat_context(self.tokenizer, messages, self.model.config.context_length,
                                      budget, trim_history=trim_history)
        end = self.tokenizer.encode_special("<|assistant_end|>")
        options = dict(max_new_tokens=budget, greedy=greedy, temperature=temperature,
                         top_k=top_k, seed=seed, use_kv_cache=self.config.use_kv_cache,
                         eos_token_id=end, forbidden_token_ids=tuple(i for i in self.tokenizer.special_token_to_id.values() if i != end))
        return PreparedChat(tuple(ids), MappingProxyType(options), dropped)

    def _prepare(self, messages, max_new_tokens=None, **kwargs):
        prepared = self.prepare_chat(messages, max_new_tokens, **kwargs)
        return _generation_inputs(prepared)

    def chat(self, messages, *, max_new_tokens=None, greedy=None, temperature=None,
             top_k=..., seed=..., trim_history=True):
        ids, options = self._prepare(messages, max_new_tokens, greedy=greedy, temperature=temperature,
                                     top_k=top_k, seed=seed, trim_history=trim_history)
        _, generated = generate_token_ids(self.model, ids, **options)
        return self.tokenizer.decode(generated)

    def stream(self, messages, *, max_new_tokens=None, greedy=None, temperature=None,
               top_k=..., seed=..., trim_history=True):
        ids, options = self._prepare(messages, max_new_tokens, greedy=greedy, temperature=temperature,
                                     top_k=top_k, seed=seed, trim_history=trim_history)
        yield from self._decode_stream(ids, options)

    def _decode_stream(self, ids, options, cancel_check=None):
        def byte_stream():
            with closing(stream_token_ids(self.model, ids, **options)) as tokens:
                for token in tokens:
                    check_cancel(cancel_check)
                    yield self.tokenizer.decode_single_token_bytes(token)
            # 只允许正常耗尽后刷新 UTF-8 尾部；取消不产生替换字符。
            check_cancel(cancel_check)

        with closing(byte_stream()) as source:
            yield from codecs.iterdecode(source, "utf-8", errors="replace")

    def stream_prepared(self, prepared: PreparedChat, metadata: GenerationMetadata, *, cancel_check=None):
        """Same token loop and UTF-8 decoder; finish metadata only on normal exhaustion."""
        if metadata != GenerationMetadata():
            raise ValueError("Use fresh GenerationMetadata for each request")
        metadata.prompt_tokens = len(prepared.prompt_ids)
        metadata.dropped_turns = prepared.dropped_turns
        ids, options = _generation_inputs(prepared)
        def on_sample(row, token):
            metadata.completion_tokens += 1
            metadata.stop_token_sampled = token == options["eos_token_id"]
        options.update(cancel_check=cancel_check, on_sample=on_sample)
        started = time.monotonic()
        try:
            yield from self._decode_stream(ids, options, cancel_check)
            check_cancel(cancel_check)
            metadata.finish_reason = "stop" if metadata.stop_token_sampled else "length"
        finally:
            metadata.generation_seconds = time.monotonic() - started
