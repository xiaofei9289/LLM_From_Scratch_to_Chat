"""统一 Messages 协议：可选 system，随后 user/assistant 交替。"""


def normalize_messages(messages: list[dict], *, for_generation: bool = False) -> list[dict]:
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty list")
    result = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in ("system", "user", "assistant"):
            raise ValueError("Unsupported message role")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Message content must be nonempty text")
        result.append({"role": message["role"], "content": content})
    # 与 Nanochat 风格的角色协议兼容：system 合并进第一个 user。
    if result[0]["role"] == "system":
        if len(result) < 2 or result[1]["role"] != "user":
            raise ValueError("system must precede a user message")
        result[1]["content"] = result[0]["content"] + "\n\n" + result[1]["content"]
        result.pop(0)
    for i, message in enumerate(result):
        if message["role"] != ("user" if i % 2 == 0 else "assistant"):
            raise ValueError("Expected alternating user/assistant roles")
    expected = "user" if for_generation else "assistant"
    if result[-1]["role"] != expected:
        raise ValueError(f"Conversation must end with {expected}")
    return result
