"""Chat 使用 SFT 模板和 Step05 自回归生成。"""
from dataclasses import dataclass
from types import MappingProxyType
from collections.abc import Mapping
import time

from Step05_inference_pipeline.inference00_config import validate_generation_options
from Step05_inference_pipeline.inference01_loader import load_for_inference
from Step05_inference_pipeline.inference03_generator import check_cancel, decode_text, stream_token_ids
from Step06_post_training.post02_chat_template import TEMPLATE_VERSION
from .chat04_context import prepare_chat_context


@dataclass(frozen=True)
class PreparedChat:
    prompt_ids: tuple[int, ...]
    options: Mapping
    dropped_turns: int


@dataclass
class GenerationMetadata:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    stop_token_sampled: bool = False
    dropped_turns: int = 0
    finish_reason: str | None = None
    generation_seconds: float = 0.0


class ChatEngine:
    def __init__(self, config, *, loaded=None):
        if loaded is None:
            loaded = load_for_inference(config, require_sft_template=TEMPLATE_VERSION)
        self.config = config
        self.model, self.tokenizer, self.checkpoint_step = loaded

    def prepare_chat(self, messages, *, trim_history=True, **overrides):
        options = self.config.generation_options(overrides)
        validate_generation_options(options["max_new_tokens"], options["greedy"], options["temperature"],
                                    options["top_k"], options["seed"], minimum=1)
        ids, dropped = prepare_chat_context(self.tokenizer, messages, self.model.config.context_length,
                                           options["max_new_tokens"], trim_history=trim_history)
        stop = self.tokenizer.encode_special("<|assistant_end|>")
        options.update(eos_token_id=stop, forbidden_token_ids=tuple(
            token for token in self.tokenizer.special_token_to_id.values() if token != stop
        ))
        return PreparedChat(tuple(ids), MappingProxyType(options), dropped)

    def chat(self, messages, **options):
        return "".join(self.stream(messages, **options))

    def stream(self, messages, **options):
        prepared = self.prepare_chat(messages, **options)
        yield from self.stream_prepared(prepared, GenerationMetadata())

    def stream_prepared(self, prepared, metadata, *, cancel_check=None):
        if metadata != GenerationMetadata():
            raise ValueError("Use fresh GenerationMetadata for each request")
        metadata.prompt_tokens = len(prepared.prompt_ids)
        metadata.dropped_turns = prepared.dropped_turns

        def on_sample(row, token):
            metadata.completion_tokens += 1
            metadata.stop_token_sampled = token == prepared.options["eos_token_id"]

        started = time.monotonic()
        try:
            tokens = stream_token_ids(self.model, prepared.prompt_ids, **prepared.options,
                                      cancel_check=cancel_check, on_sample=on_sample)
            yield from decode_text(self.tokenizer, tokens, cancel_check=cancel_check)
            check_cancel(cancel_check)
            metadata.finish_reason = "stop" if metadata.stop_token_sampled else "length"
        finally:
            metadata.generation_seconds = time.monotonic() - started
