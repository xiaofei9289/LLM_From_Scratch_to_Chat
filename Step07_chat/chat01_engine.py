"""独立对话接口：共享训练模板及 Step05 Token Generator。"""
import codecs
import math
from contextlib import closing

from Step05_inference_pipeline.inference03_generator import generate_token_ids, stream_token_ids
from Step06_post_training.post02_chat_template import TEMPLATE_VERSION
from .chat04_context import prepare_chat_context


class ChatEngine:
    def __init__(self, config):
        from Step05_inference_pipeline.inference01_loader import load_for_inference
        self.config = config
        self.model, self.tokenizer, self.checkpoint_step = load_for_inference(
            config, require_sft_template=TEMPLATE_VERSION)

    def _prepare(self, messages, max_new_tokens=None, *, greedy=None, temperature=None,
                 top_k=..., seed=..., trim_history=True):
        # Ellipsis 表示继承默认配置；显式 None 表示关闭 Top-K / 随机 seed。
        budget = self.config.max_new_tokens if max_new_tokens is None else max_new_tokens
        greedy = self.config.greedy if greedy is None else greedy
        temperature = self.config.temperature if temperature is None else temperature
        top_k = self.config.top_k if top_k is ... else top_k
        seed = self.config.seed if seed is ... else seed
        if type(greedy) is not bool:
            raise ValueError("greedy must be bool")
        if type(temperature) not in (int, float) or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and > 0")
        if top_k is not None and (type(top_k) is not int or top_k < 1):
            raise ValueError("top_k must be >= 1 or None")
        if seed is not None and (type(seed) is not int or not -(2**63) <= seed < 2**64):
            raise ValueError("seed must be a valid integer or None")
        ids, _ = prepare_chat_context(self.tokenizer, messages, self.model.config.context_length,
                                      budget, trim_history=trim_history)
        end = self.tokenizer.encode_special("<|assistant_end|>")
        return ids, dict(max_new_tokens=budget, greedy=greedy, temperature=temperature,
                         top_k=top_k, seed=seed, use_kv_cache=self.config.use_kv_cache,
                         eos_token_id=end, forbidden_token_ids=[i for i in self.tokenizer.special_token_to_id.values() if i != end])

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
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        with closing(stream_token_ids(self.model, ids, **options)) as tokens:
            for token in tokens:
                text = decoder.decode(self.tokenizer.decode_single_token_bytes(token), final=False)
                if text:
                    yield text
        tail = decoder.decode(b"", final=True)
        if tail:
            yield tail
