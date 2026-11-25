"""Stage 5 推理入口。

从项目根目录运行：
    uv run python -m Step05_inference_pipeline.inference05_run
"""

from .inference00_config import InferenceConfig
from .inference04_engine import InferenceEngine


def main():
    config = InferenceConfig()

    engine = InferenceEngine(config)

    print(f"Device: {next(engine.model.parameters()).device}")
    print(f"Checkpoint Step: {engine.checkpoint_step}")
    print(f"Prompt: {config.prompt}")
    print(f"Mode: {'greedy' if config.greedy else 'sampling'}")
    print("\nGenerated text:\n")
    for chunk in engine.stream(config.prompt, include_prompt=True):
        print(chunk, end="", flush=True)
    print()


if __name__ == "__main__":
    main()
