"""统一推理接口：加载一次模型，复用文本生成模块。"""

from collections.abc import Iterator

from .inference00_config import InferenceConfig
from .inference01_loader import load_for_inference
from .inference03_generator import generate_text, stream_text, generate_batch_text


# 区分未指定参数与显式传入 None（关闭 Top-K 或使用随机 Seed）。
_DEFAULT = object()


class InferenceEngine:
    def __init__(self, config: InferenceConfig):
        self.config = config

        self.model, self.tokenizer, self.checkpoint_step = load_for_inference(config)

    def _generation_options(
        self,
        prompt: str,
        max_new_tokens: int | None = None,
        greedy: bool | None = None,
        temperature: float | None = None,
        top_k: int | None = _DEFAULT,
        stop_at_eos: bool | None = None,
        seed: int | None = _DEFAULT,
        include_prompt: bool = True,
        use_kv_cache: bool | None = None,
    ) -> dict:
        """统一解析生成接口的默认参数。"""
        cfg = self.config
        return dict(
            prompt=prompt,
            max_new_tokens=cfg.max_new_tokens if max_new_tokens is None else max_new_tokens,
            greedy=cfg.greedy if greedy is None else greedy,
            temperature=cfg.temperature if temperature is None else temperature,
            top_k=cfg.top_k if top_k is _DEFAULT else top_k,
            stop_at_eos=cfg.stop_at_eos if stop_at_eos is None else stop_at_eos,
            seed=cfg.seed if seed is _DEFAULT else seed,
            include_prompt=include_prompt,
            use_kv_cache=cfg.use_kv_cache if use_kv_cache is None else use_kv_cache,
        )

    def generate(
        self,
        prompt: str,
        max_new_tokens: int | None = None,
        greedy: bool | None = None,
        temperature: float | None = None,
        top_k: int | None = _DEFAULT,
        stop_at_eos: bool | None = None,
        seed: int | None = _DEFAULT,
        include_prompt: bool = True,
        use_kv_cache: bool | None = None,
    ) -> str:
        """一次性返回文本，默认包含 Prompt。"""
        return generate_text(self.model, self.tokenizer, **self._generation_options(
            prompt, max_new_tokens, greedy, temperature, top_k, stop_at_eos,
            seed, include_prompt, use_kv_cache,
        ))

    def stream(
        self,
        prompt: str,
        max_new_tokens: int | None = None,
        greedy: bool | None = None,
        temperature: float | None = None,
        top_k: int | None = _DEFAULT,
        stop_at_eos: bool | None = None,
        seed: int | None = _DEFAULT,
        include_prompt: bool = False,
        use_kv_cache: bool | None = None,
    ) -> Iterator[str]:
        """流式返回文本片段，默认只返回新生成内容。"""
        return stream_text(self.model, self.tokenizer, **self._generation_options(
            prompt, max_new_tokens, greedy, temperature, top_k, stop_at_eos,
            seed, include_prompt, use_kv_cache,
        ))

    def generate_batch(
        self,
        prompt: str,
        num_samples: int = 1,
        max_new_tokens: int | None = None,
        greedy: bool | None = None,
        temperature: float | None = None,
        top_k: int | None = _DEFAULT,
        stop_at_eos: bool | None = None,
        seed: int | None = _DEFAULT,
        include_prompt: bool = True,
        use_kv_cache: bool | None = None,
    ) -> list[str]:
        """针对同一 Prompt 并行生成 num_samples 个回答。"""
        return generate_batch_text(
            self.model, self.tokenizer, num_samples=num_samples,
            **self._generation_options(
                prompt, max_new_tokens, greedy, temperature, top_k, stop_at_eos,
                seed, include_prompt, use_kv_cache,
            ),
        )
