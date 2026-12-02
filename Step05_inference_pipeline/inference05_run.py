"""在终端流式运行 GPT 续写。"""
import argparse

from .inference00_config import InferenceConfig
from .inference04_engine import InferenceEngine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--greedy", action="store_true")
    args = parser.parse_args()
    engine = InferenceEngine(InferenceConfig(
        checkpoint_path=args.checkpoint, tokenizer_path=args.tokenizer, device=args.device,
        max_new_tokens=args.max_new_tokens, greedy=args.greedy,
    ))
    for chunk in engine.stream(args.prompt, include_prompt=True):
        print(chunk, end="", flush=True)
    print()


if __name__ == "__main__":
    main()
