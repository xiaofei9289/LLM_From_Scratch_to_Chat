"""最小多轮终端 Chat，不引入 Web/Session Manager。"""
import argparse
from Step05_inference_pipeline.inference00_config import InferenceConfig
from .chat01_engine import ChatEngine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--greedy", action="store_true")
    args = parser.parse_args()
    engine = ChatEngine(InferenceConfig(checkpoint_path=args.checkpoint, tokenizer_path=args.tokenizer,
        device=args.device, max_new_tokens=args.max_new_tokens, greedy=args.greedy))
    history = []
    while True:
        try:
            text = input("User> ")
        except (EOFError, KeyboardInterrupt):
            break
        if text == "/quit":
            break
        if text == "/reset":
            history.clear()
            continue
        if not text.strip():
            continue
        messages = [*history, {"role": "user", "content": text}]
        try:
            print("Assistant> ", end="", flush=True)
            parts = []
            for part in engine.stream(messages):
                parts.append(part)
                print(part, end="", flush=True)
            print()
        except ValueError as exc:
            print(f"\n{exc}; /reset clears history")
            continue
        answer = "".join(parts)
        if answer.strip():
            history = [*messages, {"role": "assistant", "content": answer}]


if __name__ == "__main__":
    main()
