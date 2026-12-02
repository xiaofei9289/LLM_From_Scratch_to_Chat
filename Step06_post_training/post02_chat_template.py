"""训练和推理唯一共享的 Token-level Chat Template。"""
from .post01_conversation import normalize_messages

TEMPLATE_VERSION = "messages_v1_system_into_user_assistant_end"


def _assemble(tokenizer, messages, bodies, *, for_generation=False):
    ids, mask = [tokenizer.encode_special("<|bos|>")], [0]
    for message, body in zip(messages, bodies, strict=True):
        role = message["role"]
        segment = [tokenizer.encode_special(f"<|{role}_start|>"), *body,
                   tokenizer.encode_special(f"<|{role}_end|>")]
        ids.extend(segment)
        mask.extend([0] + [int(role == "assistant")] * (len(segment) - 1))
    if for_generation:
        ids.append(tokenizer.encode_special("<|assistant_start|>"))
        mask.append(0)
    return ids, mask


def render_conversation(tokenizer, messages, *, for_generation=False, encode_body=None):
    messages = normalize_messages(messages, for_generation=for_generation)
    encode_body = encode_body or tokenizer.encode_ordinary
    bodies = (encode_body(m["content"]) for m in messages)
    return _assemble(tokenizer, messages, bodies, for_generation=for_generation)


def render_normalized_batch(tokenizer, conversations, *, num_threads=8):
    """批量编码已通过 normalize_messages 的训练对话，保留原顺序及消息边界。"""
    if not conversations:
        return []
    texts = [m["content"] for messages in conversations for m in messages]
    encoded = tokenizer.encode_batch(texts, num_threads=num_threads)
    if len(encoded) != len(texts):
        raise ValueError("Encoded message count mismatch")
    bodies = iter(encoded)
    results = []
    for messages in conversations:
        results.append(_assemble(tokenizer, messages, [next(bodies) for _ in messages]))
    return results
