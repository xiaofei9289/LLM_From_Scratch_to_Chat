"""Chat 上下文预算：保留 system 和当前 user，只裁剪最早完整轮次。"""
from functools import cache
from Step06_post_training.post02_chat_template import render_conversation


def prepare_chat_context(tokenizer, messages, context_length, max_new_tokens, *, trim_history=True):
    """返回 (prompt_ids, dropped_turns)，不修改调用方的原始 Messages。

    首次渲染验证完整对话，避免非法历史被裁剪掩盖。裁剪前保留原始
    system，交给共享模板重新合并至新的首个 user；不直接截断 Token。
    """
    if type(context_length) is not int or context_length <= 0:
        raise ValueError("context_length must be a positive integer")
    if type(trim_history) is not bool:
        raise ValueError("trim_history must be bool")
    if type(max_new_tokens) is not int or not 0 < max_new_tokens < context_length:
        raise ValueError("Prompt + max_new_tokens exceeds context or invalid generation budget")
    encode_body = cache(tokenizer.encode_ordinary)
    ids, _ = render_conversation(tokenizer, messages, for_generation=True, encode_body=encode_body)
    limit = context_length - max_new_tokens
    if len(ids) <= limit:
        return ids, 0
    if trim_history:
        start = int(messages[0]["role"] == "system")
        system = messages[:start]
        dropped = 0
        # 合法生成对话：可选 system + 若干完整 pair + 当前 user。
        while len(messages) - start - 2 * dropped > 1:
            dropped += 1
            retained = system + messages[start + 2 * dropped:]
            ids, _ = render_conversation(tokenizer, retained, for_generation=True, encode_body=encode_body)
            if len(ids) <= limit:
                return ids, dropped
    raise ValueError("Prompt + max_new_tokens exceeds context; reduce budget or shorten current input/history")
