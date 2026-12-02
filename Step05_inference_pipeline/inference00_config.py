from dataclasses import dataclass
import math


@dataclass
class InferenceConfig:
    checkpoint_path: str = ""
    tokenizer_path: str = ""
    device: str = "auto"
    max_new_tokens: int = 100
    greedy: bool = False
    temperature: float = 0.8
    top_k: int | None = None
    stop_at_eos: bool = False  # Base 生成下一个 BOS 时停止。
    seed: int | None = 42
    use_kv_cache: bool = True

    def generation_options(self, overrides):
        return dict(max_new_tokens=self.max_new_tokens, greedy=self.greedy, temperature=self.temperature,
                    top_k=self.top_k, seed=self.seed, use_kv_cache=self.use_kv_cache) | overrides


def validate_generation_options(budget, greedy, temperature, top_k, seed, *, minimum=0):
    if type(budget) is not int or budget < minimum:
        raise ValueError(f"max_new_tokens must be an integer >= {minimum}")
    if type(greedy) is not bool:
        raise ValueError("greedy must be bool")
    if type(temperature) not in (int, float) or not 0 < temperature < math.inf:
        raise ValueError("temperature must be finite and > 0")
    if top_k is not None and (type(top_k) is not int or top_k < 1):
        raise ValueError("top_k must be >= 1 or None")
    if seed is not None and (type(seed) is not int or not -(2**63) <= seed < 2**64):
        raise ValueError("seed must be a valid integer or None")
