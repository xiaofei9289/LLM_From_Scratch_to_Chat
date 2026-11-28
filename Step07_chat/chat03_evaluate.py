"""固定历史与连续多轮 Chat Generation 记录；不是自动质量评分。"""
import argparse
import json
from pathlib import Path
from Step05_inference_pipeline.inference00_config import InferenceConfig
from Step06_post_training.post03_sft_data import sha256_file
from Step06_post_training.post02_chat_template import TEMPLATE_VERSION
from .chat01_engine import ChatEngine


def evaluate_case(engine, case):
    """旧 messages 格式保持兼容；user_turns 使用模型自身生成的历史。"""
    if ("messages" in case) == ("user_turns" in case):
        raise ValueError("Specify exactly one of messages or user_turns")
    if "messages" in case:
        # 固定历史 benchmark 不得静默删除预设上下文。
        messages = case["messages"]
        return {"messages": messages, "response": engine.chat(messages, trim_history=False)}
    turns = case["user_turns"]
    if not isinstance(turns, list) or not turns or any(not isinstance(t, str) or not t.strip() for t in turns):
        raise ValueError("user_turns must be a nonempty list of nonempty strings")
    system = case.get("system")
    if system is not None and (not isinstance(system, str) or not system.strip()):
        raise ValueError("system must be nonempty text")
    history = [] if system is None else [{"role": "system", "content": system}]
    result = {"mode": "continuous", "user_turns": turns, "system": system, "turns": [], "status": "completed"}
    for user in turns:
        messages = [*history, {"role": "user", "content": user}]
        response = engine.chat(messages)
        result["turns"].append({"messages": messages, "response": response})
        if not response.strip():
            result["status"] = "empty_response"
            break  # 不伪造 Assistant 内容，不提交不完整历史。
        history = [*messages, {"role": "assistant", "content": response}]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "tokenizer", "prompts", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    engine = ChatEngine(InferenceConfig(checkpoint_path=args.checkpoint, tokenizer_path=args.tokenizer,
        device=args.device, greedy=True, max_new_tokens=args.max_new_tokens))
    result = {"checkpoint_step": engine.checkpoint_step, "checkpoint_sha256": sha256_file(args.checkpoint),
              "tokenizer_sha256": engine.tokenizer.fingerprint, "template_version": TEMPLATE_VERSION,
              "prompts_sha256": sha256_file(args.prompts), "greedy": True,
              "max_new_tokens": args.max_new_tokens,
              "context_policy": {"fixed": "strict", "continuous": "trim_oldest_complete_turns"},
              "generations": []}
    with open(args.prompts, encoding="utf-8") as file:
        for line in file:
            if line.strip():
                result["generations"].append(evaluate_case(engine, json.loads(line)))
    if not result["generations"]:
        raise ValueError("No generation cases evaluated")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
    print(f"Saved {len(result['generations'])} generations to {output}")


if __name__ == "__main__":
    main()
