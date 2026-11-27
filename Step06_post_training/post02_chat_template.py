"""训练和推理唯一共享的 Token-level Chat Template。"""
from .post01_conversation import normalize_messages

TEMPLATE_VERSION = "messages_v1_system_into_user_assistant_end"


def render_conversation(tokenizer, messages, *, for_generation=False):
    messages = normalize_messages(messages, for_generation=for_generation)
    ids, mask = [tokenizer.encode_special("<|bos|>")], [0]
    for message in messages:
        role = message["role"]
        body = tokenizer.encode_ordinary(message["content"])
        segment = [tokenizer.encode_special(f"<|{role}_start|>"), *body,
                   tokenizer.encode_special(f"<|{role}_end|>")]
        ids.extend(segment)
        mask.extend([0] + [int(role == "assistant")] * (len(segment) - 1))
    if for_generation:
        ids.append(tokenizer.encode_special("<|assistant_start|>"))
        mask.append(0)
    return ids, mask
