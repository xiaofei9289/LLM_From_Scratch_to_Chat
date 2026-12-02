"""加载一次模型，复用流式、文本和同 Prompt 批量生成。"""
from .inference01_loader import load_for_inference
from .inference03_generator import generate_batch_text, generate_text, stream_text


class InferenceEngine:
    def __init__(self, config):
        self.config = config
        self.model, self.tokenizer, self.checkpoint_step = load_for_inference(config)

    def options(self, overrides):
        return self.config.generation_options(dict(stop_at_eos=self.config.stop_at_eos) | overrides)

    def generate(self, prompt, **options):
        return generate_text(self.model, self.tokenizer, prompt, **self.options(options))

    def stream(self, prompt, **options):
        return stream_text(self.model, self.tokenizer, prompt, **self.options(options))

    def generate_batch(self, prompt, num_samples=1, **options):
        return generate_batch_text(self.model, self.tokenizer, prompt, num_samples=num_samples, **self.options(options))
