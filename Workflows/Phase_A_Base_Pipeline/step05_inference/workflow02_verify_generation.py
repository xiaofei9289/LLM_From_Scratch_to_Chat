"""检查静态 KV Cache 的 Prefill、Decode 与完整前向。"""
import torch

from Step03_model.model01_components.component06_kv_cache import KVCache
from Step05_inference_pipeline.inference03_generator import decode, generate_token_ids, prefill
from .workflow01_verify_loading import inference_parser, load_engine


@torch.inference_mode()
def main():
    args = inference_parser(__doc__).parse_args()
    engine = load_engine(args)
    model, tokenizer = engine.model, engine.tokenizer
    ids = [tokenizer.encode_special("<|bos|>"), *tokenizer.encode_ordinary(args.prompt)]
    full, generated = generate_token_ids(model, ids, max_new_tokens=args.max_new_tokens, greedy=True,
                                         forbidden_token_ids=tuple(tokenizer.special_token_to_id.values()))
    device = next(model.parameters()).device
    caches = [KVCache(model.config.context_length) for _ in model.blocks]
    logits = prefill(model, ids, caches)
    for position in range(len(ids), len(full)):
        expected = model(torch.tensor([full[:position]], device=device))[0, -1]
        torch.testing.assert_close(logits, expected, rtol=1e-4, atol=1e-5)
        logits = decode(model, full[position], caches)
    print("PASS — cached logits match full forward")
    print(tokenizer.decode(generated))


if __name__ == "__main__":
    main()
