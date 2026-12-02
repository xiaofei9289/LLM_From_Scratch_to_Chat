"""最小多轮终端 Chat，自动裁剪旧完整轮次，不引入 Session Manager。"""
import argparse
from contextlib import closing
from Step05_inference_pipeline.inference00_config import InferenceConfig, validate_generation_options
from .chat01_engine import ChatEngine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int)
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int, default=42)
    seeds.add_argument("--random-seed", action="store_true")
    parser.add_argument("--system")
    args = parser.parse_args()
    if args.system is not None and not args.system.strip():
        parser.error("--system must be nonempty")
    seed = None if args.random_seed else args.seed
    try:
        validate_generation_options(args.max_new_tokens, args.greedy, args.temperature, args.top_k, seed, minimum=1)
    except ValueError as exc:
        parser.error(str(exc))
    engine = ChatEngine(InferenceConfig(checkpoint_path=args.checkpoint, tokenizer_path=args.tokenizer,
        device=args.device, max_new_tokens=args.max_new_tokens, greedy=args.greedy,
        temperature=args.temperature, top_k=args.top_k, seed=seed))
    system = [] if args.system is None else [{"role": "system", "content": args.system}]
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
        messages = [*system, *history, {"role": "user", "content": text}]
        try:
            print("Assistant> ", end="", flush=True)
            parts = []
            with closing(engine.stream(messages)) as stream:
                for part in stream:
                    parts.append(part)
                    print(part, end="", flush=True)
            print()
        except ValueError as exc:
            print(f"\n{exc}; shorten input or /reset")
            continue
        except KeyboardInterrupt:
            print("\nGeneration interrupted; history unchanged")
            continue
        answer = "".join(parts)
        if answer.strip():
            history.extend([{"role": "user", "content": text}, {"role": "assistant", "content": answer}])


if __name__ == "__main__":
    main()
