"""Step05.6：真实模型 Streaming 与 UTF-8 增量解码验证。"""

import argparse
import hashlib
from contextlib import closing
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

from Step05_inference_pipeline.inference03_generator import (
    generate_token_ids, stream_token_ids,
)

ROOT = Path(__file__).resolve().parents[3]
TOKENIZER = ROOT / "outputs/verification/step01/tokenizer.json"
CHECKPOINT_ROOT = ROOT / "outputs/verification/step04"
TOKENIZER_SHA = "cf0c11bcced4df684f3cf58d63f6b8327ce600bb078a3d31ae15376d79ee6e6e"
PROMPT = "Once upon a time"


class Checks:
    def __init__(self):
        self.passed = self.total = 0

    def check(self, name, ok):
        self.total += 1
        self.passed += int(bool(ok))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_case(checks, engine, name, prompt, count, greedy, cache):
    """比较相同配置下 Token 流、文本流和一次性生成。"""
    model, tokenizer = engine.model, engine.tokenizer
    ids = tokenizer.encode(prompt, prepend="<|bos|>")
    before = ids.copy()
    options = dict(max_new_tokens=count, greedy=greedy, temperature=0.8,
                   top_k=20, seed=42, use_kv_cache=cache)
    token_options = dict(options, forbidden_token_ids=list(tokenizer.special_token_to_id.values()))
    full, new = generate_token_ids(model, ids, **token_options)
    streamed = list(stream_token_ids(model, ids, **token_options))
    print(f"\n{name}: prompt={len(ids)} tokens | generated={len(new)} | cache={cache}")
    checks.check(f"{name}: token stream equals collected generation",
                 streamed == new and len(new) == count and ids == before
                 and full == before + new)

    # include_prompt 两种模式分别验证；文本片段不必与 Token 一一对应。
    for include_prompt in (False, True):
        text_options = dict(options, stop_at_eos=False, include_prompt=include_prompt)
        chunks = list(engine.stream(prompt, **text_options))
        text = engine.generate(prompt, **text_options)
        expected = tokenizer.decode(full[1:] if include_prompt else new)
        ok = "".join(chunks) == text == expected and all(isinstance(c, str) and c for c in chunks)
        # 两种模式合并为一项检查。
        if not include_prompt:
            continuation_ok = ok
            print(f"Text chunks ({len(chunks)}): {chunks!r}")
        else:
            checks.check(f"{name}: text stream equals full generation (both prompt modes)",
                         continuation_ok and ok)


def verify_zero_and_close(checks, engine):
    """观察实际 Forward：流应按需执行，关闭后不再继续计算。"""
    calls = []
    handle = engine.model.register_forward_hook(lambda *args: calls.append(1))
    try:
        zero = list(engine.stream(PROMPT, max_new_tokens=0, include_prompt=False))
        zero_full = list(engine.stream(PROMPT, max_new_tokens=0, include_prompt=True))
        checks.check("Zero generation: prompt policy and no model forward",
                     zero == [] and "".join(zero_full) == PROMPT and not calls)

        options = dict(max_new_tokens=16, greedy=True, stop_at_eos=False,
                       include_prompt=False, use_kv_cache=True)
        with closing(engine.stream(PROMPT, **options)) as stream:
            lazy = not calls
            first = next(stream, None)
            consumed = len(calls)
        closed = next(stream, None) is None and len(calls) == consumed
        # 同一 Engine 在关闭旧流后可以继续正常生成。
        expected = engine.generate(PROMPT, **options)
        recovered = "".join(engine.stream(PROMPT, **options))
        checks.check("Lazy stream, early close and engine reuse",
                     lazy and isinstance(first, str) and bool(first)
                     and 0 < consumed < 16 and closed
                     and expected.startswith(first) and recovered == expected)
        print(f"First chunk: {first!r} | forwards before close: {consumed}/16")
    finally:
        handle.remove()


def verify_utf8(checks, engine):
    """使用真实词表和模型，固定采样结果以覆盖跨 Token 字符与末尾残缺字节。"""
    # 普通预训练模型不会保证生成指定 Unicode 字符，因此仅在本检查控制采样器。
    raw = "你🙂".encode("utf-8") + bytes.fromhex("e4 bd")
    tokenizer = engine.tokenizer
    specials = set(tokenizer.special_token_to_id.values())
    byte_ids = {b: i for i, b in tokenizer.vocab.items() if i not in specials and len(b) == 1}
    forced_ids = [byte_ids[bytes([b])] for b in raw]
    target = "Step05_inference_pipeline.inference03_generator.sample_next_tokens"
    options = dict(max_new_tokens=len(forced_ids), greedy=True, stop_at_eos=False,
                   include_prompt=False, use_kv_cache=True)
    with patch(target, side_effect=[[i] for i in forced_ids]) as sampler:
        chunks = list(engine.stream(PROMPT, **options))
        calls = sampler.call_count
    with patch(target, side_effect=[[i] for i in forced_ids]):
        text = engine.generate(PROMPT, **options)
    expected = raw.decode("utf-8", errors="replace")
    checks.check("Controlled UTF-8: split characters and final incomplete bytes",
                 chunks == ["你", "🙂", "\ufffd"] and calls == len(forced_ids)
                 and "".join(chunks) == text == expected == tokenizer.decode(forced_ids))
    print(f"Controlled byte tokens: {forced_ids} | chunks: {chunks!r}")


def main():
    from Step05_inference_pipeline.inference00_config import InferenceConfig
    from Step05_inference_pipeline.inference04_engine import InferenceEngine

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["both", "cpu", "cuda"], default="both")
    parser.add_argument("--version", type=int, default=2)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--tokenizer-path", type=Path, default=TOKENIZER)
    args = parser.parse_args()
    if args.version <= 0:
        parser.error("version must be positive")
    if args.device in ("both", "cuda") and not torch.cuda.is_available():
        parser.error("CUDA unavailable; use --device cpu for CPU-only verification")
    devices = ["cpu", "cuda"] if args.device == "both" else [args.device]
    torch.set_num_threads(1)
    start = perf_counter()
    path = (args.checkpoint_dir or CHECKPOINT_ROOT / f"v{args.version:03d}") / "checkpoint_step_200.pt"
    tokenizer_path = args.tokenizer_path
    before = {p: fingerprint(p) for p in (tokenizer_path, path)}
    checks = Checks()
    print("=== Step05 - Real Streaming Verification ===")
    print(f"Checkpoint: {path}\nTokenizer: {tokenizer_path}\nPyTorch: {torch.__version__}")
    checks.check("Accepted tokenizer identity", before[tokenizer_path] == TOKENIZER_SHA)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    checks.check("Checkpoint binds accepted tokenizer", saved.get("tokenizer_sha256") == before[tokenizer_path])
    del saved
    for device in devices:
        print(f"\n--- {device.upper()} / FP32 ---")
        if device == "cuda":
            print(f"GPU: {torch.cuda.get_device_name(0)}")
        engine = InferenceEngine(InferenceConfig(checkpoint_path=str(path),
                                 tokenizer_path=str(tokenizer_path), device=device))
        model = engine.model
        checks.check("Loaded step 200 in evaluation mode on requested device",
                     engine.checkpoint_step == 200 and not model.training
                     and model.config.context_length == 128
                     and next(model.parameters()).device.type == device
                     and next(model.parameters()).dtype == torch.float32)
        verify_case(checks, engine, "Greedy short prompt", PROMPT, 16, True, True)
        verify_case(checks, engine, "Seeded top-k Unicode prompt", "你好🙂 Once upon a time", 24, False, True)
        long_prompt = (PROMPT + ". ") * 32
        verify_case(checks, engine, "Long prompt (no cache)", long_prompt, 8, True, False)
        verify_zero_and_close(checks, engine)
        verify_utf8(checks, engine)
    checks.check("Original tokenizer and checkpoint unchanged",
                 all(fingerprint(p) == digest for p, digest in before.items()))
    print(f"\nChecks: {checks.passed}/{checks.total} passed")
    print(f"Elapsed: {perf_counter()-start:.2f}s")
    print(f"Streaming Verification: {'PASSED' if checks.passed == checks.total else 'FAILED'}")
    raise SystemExit(0 if checks.passed == checks.total else 1)


if __name__ == "__main__":
    main()
