"""固定历史与连续多轮 Chat Generation 记录；不是自动质量评分。"""
import argparse
import hashlib
import io
import json
from pathlib import Path
from Step05_inference_pipeline.inference00_config import InferenceConfig
from Step06_post_training.post03_sft_data import sha256_file
from Step06_post_training.post02_chat_template import TEMPLATE_VERSION
from Step06_post_training.post01_conversation import normalize_messages
from Step05_inference_pipeline.inference00_config import validate_generation_options
from .chat01_engine import ChatEngine


def _validate_case(case):
    if not isinstance(case, dict):
        raise ValueError("Generation case must be a JSON object")
    if ("messages" in case) == ("user_turns" in case):
        raise ValueError("Specify exactly one of messages or user_turns")
    if "messages" in case:
        normalize_messages(case["messages"], for_generation=True)
        return
    turns = case["user_turns"]
    if not isinstance(turns, list) or not turns or any(not isinstance(t, str) or not t.strip() for t in turns):
        raise ValueError("user_turns must be a nonempty list of nonempty strings")
    system = case.get("system")
    if system is not None and (not isinstance(system, str) or not system.strip()):
        raise ValueError("system must be nonempty text")


def evaluate_case(engine, case):
    """旧 messages 格式保持兼容；user_turns 使用模型自身生成的历史。"""
    _validate_case(case)
    if "messages" in case:
        messages = case["messages"]
        return {"messages": messages, "response": engine.chat(messages, trim_history=False)}
    turns, system = case["user_turns"], case.get("system")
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
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    validate_generation_options(args.max_new_tokens, True, 0.8, None, 42, minimum=1)
    raw = Path(args.prompts).read_bytes()
    # 同一份字节用于哈希和解析；保留原文本文件的 universal newline 语义。
    cases = [json.loads(line) for line in io.StringIO(raw.decode("utf-8"), newline=None) if line.strip()]
    if not cases:
        raise ValueError("No generation cases evaluated")
    for case in cases:
        _validate_case(case)
    checkpoint_sha = sha256_file(args.checkpoint)
    tokenizer_sha = sha256_file(args.tokenizer)
    engine = ChatEngine(InferenceConfig(checkpoint_path=args.checkpoint, tokenizer_path=args.tokenizer,
        device=args.device, greedy=True, max_new_tokens=args.max_new_tokens))
    if engine.tokenizer.fingerprint != tokenizer_sha:
        raise ValueError("Tokenizer changed during Chat loading")
    result = {"checkpoint_step": engine.checkpoint_step, "checkpoint_sha256": checkpoint_sha,
              "tokenizer_sha256": tokenizer_sha, "template_version": TEMPLATE_VERSION,
              "prompts_sha256": hashlib.sha256(raw).hexdigest(), "greedy": True,
              "max_new_tokens": args.max_new_tokens,
              "context_policy": {"fixed": "strict", "continuous": "trim_oldest_complete_turns"},
              "generations": [evaluate_case(engine, case) for case in cases]}
    if sha256_file(args.checkpoint) != checkpoint_sha:
        raise ValueError("Checkpoint changed during Chat evaluation")
    if sha256_file(args.tokenizer) != tokenizer_sha:
        raise ValueError("Tokenizer changed during Chat evaluation")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
    print(f"Saved {len(result['generations'])} generations to {output}")


if __name__ == "__main__":
    main()
