"""固定 prompts 的 Chat Generation 记录；不声称自动评价回答质量。"""
import argparse
import json
from pathlib import Path
from Step05_inference_pipeline.inference00_config import InferenceConfig
from Step06_post_training.post03_sft_data import sha256_file
from Step06_post_training.post02_chat_template import TEMPLATE_VERSION
from .chat01_engine import ChatEngine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "tokenizer", "prompts", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()
    engine = ChatEngine(InferenceConfig(checkpoint_path=args.checkpoint, tokenizer_path=args.tokenizer,
        device=args.device, greedy=True, max_new_tokens=args.max_new_tokens))
    result = {"checkpoint_step": engine.checkpoint_step, "checkpoint_sha256": sha256_file(args.checkpoint),
              "tokenizer_sha256": engine.tokenizer.fingerprint, "template_version": TEMPLATE_VERSION,
              "prompts_sha256": sha256_file(args.prompts), "greedy": True,
              "max_new_tokens": args.max_new_tokens, "generations": []}
    with open(args.prompts, encoding="utf-8") as file:
        for line in file:
            if line.strip():
                messages = json.loads(line)["messages"]
                result["generations"].append({"messages": messages, "response": engine.chat(messages)})
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
    print(f"Saved {len(result['generations'])} generations to {output}")


if __name__ == "__main__":
    main()
