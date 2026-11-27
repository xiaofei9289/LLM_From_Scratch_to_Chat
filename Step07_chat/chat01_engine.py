"""独立对话接口：共享训练模板及 Step05 Token Generator。"""
import codecs
from contextlib import closing

from Step05_inference_pipeline.inference03_generator import generate_token_ids, stream_token_ids
from Step06_post_training.post01_conversation import normalize_messages
from Step06_post_training.post02_chat_template import TEMPLATE_VERSION, render_conversation


class ChatEngine:
    def __init__(self, config):
        from Step05_inference_pipeline.inference01_loader import load_for_inference
        self.config = config
        self.model, self.tokenizer, self.checkpoint_step = load_for_inference(
            config, require_sft_template=TEMPLATE_VERSION)

    def _prepare(self, messages, max_new_tokens=None):
        # 先合并 system，保持训练与推理协议一致。
        # 保守首版：不静默截断任何对话或 system，超长直接报错。
        normalized = normalize_messages(messages, for_generation=True)
        ids, _ = render_conversation(self.tokenizer, normalized, for_generation=True)
        budget = self.config.max_new_tokens if max_new_tokens is None else max_new_tokens
        if type(budget) is not int or budget <= 0 or len(ids) + budget > self.model.config.context_length:
            raise ValueError("Prompt + max_new_tokens exceeds context; reduce budget or remove old complete turns")
        end = self.tokenizer.encode_special("<|assistant_end|>")
        return ids, dict(max_new_tokens=budget, greedy=self.config.greedy, temperature=self.config.temperature,
                         top_k=self.config.top_k, seed=self.config.seed, use_kv_cache=self.config.use_kv_cache,
                         eos_token_id=end, forbidden_token_ids=[i for i in self.tokenizer.special_token_to_id.values() if i != end])

    def chat(self, messages, *, max_new_tokens=None):
        ids, options = self._prepare(messages, max_new_tokens)
        _, generated = generate_token_ids(self.model, ids, **options)
        return self.tokenizer.decode(generated)

    def stream(self, messages, *, max_new_tokens=None):
        ids, options = self._prepare(messages, max_new_tokens)
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        with closing(stream_token_ids(self.model, ids, **options)) as tokens:
            for token in tokens:
                text = decoder.decode(self.tokenizer.decode_single_token_bytes(token), final=False)
                if text:
                    yield text
        tail = decoder.decode(b"", final=True)
        if tail:
            yield tail
