"""Step05.5：真实模型生成、KV Cache 一致性与性能诊断。"""

import argparse
import hashlib
from pathlib import Path
from statistics import median
from time import perf_counter
from contextlib import closing

import torch

from Step05_inference_pipeline.inference03_generator import (
    generate_token_ids, stream_token_ids,
)

ROOT = Path(__file__).resolve().parents[3]
TOKENIZER = ROOT / "outputs/verification/step01/tokenizer.json"
CHECKPOINT_ROOT = ROOT / "outputs/verification/step04"
TOKENIZER_SHA = "cf0c11bcced4df684f3cf58d63f6b8327ce600bb078a3d31ae15376d79ee6e6e"
PROMPT = "Once upon a time"


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Checks:
    def __init__(self):
        self.total = self.passed = 0

    def check(self, name, ok):
        self.total += 1
        self.passed += int(bool(ok))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")


def generate_with_trace(model, ids, count, forbidden, use_cache):
    """观察实际 Forward，不修改模型或生成逻辑。"""
    trace, logits = [], []

    def observe(module, args, kwargs, output):
        cache = kwargs.get("kv_cache")
        trace.append((args[0].size(1), cache is not None))
        logits.append(output[:, -1, :].detach().cpu())

    handle = model.register_forward_hook(observe, with_kwargs=True)
    try:
        full, new = generate_token_ids(
            model, ids, max_new_tokens=count, greedy=True,
            forbidden_token_ids=forbidden, use_kv_cache=use_cache,
        )
    finally:
        handle.remove()
    return full, new, trace, logits


def expected_trace(length, count, capacity, use_cache):
    """每个生成 Token 对应一次 Forward；溢出后回退完整窗口。"""
    return [
        (1, True) if use_cache and 0 < i and length + i <= capacity
        else (min(length + i, capacity), use_cache and i == 0 and length <= capacity)
        for i in range(count)
    ]


def verify_case(checks, model, ids, count, forbidden, name):
    capacity = model.config.context_length
    print(f"\n{name}: prompt={len(ids)} tokens | max_new_tokens={count}")
    before = list(ids)
    a, new_a, trace_a, logits_a = generate_with_trace(model, ids, count, forbidden, False)
    b, new_b, trace_b, logits_b = generate_with_trace(model, ids, count, forbidden, True)
    same = (new_a == new_b and len(new_a) == count and a == b == before + new_a
            and ids == before and all(t not in forbidden for t in new_a))
    checks.check(f"{name}: greedy token IDs, length and prompt unchanged", same)
    checks.check(f"{name}: actual forward path and cache fallback",
                 trace_a == expected_trace(len(ids), count, capacity, False)
                 and trace_b == expected_trace(len(ids), count, capacity, True))
    # 只有相同历史下的 Logits 才有可比性；不同生成历史不能作为数值一致性证据。
    comparable = same and len(logits_a) == len(logits_b) == count
    error = max((x - y).abs().max().item() for x, y in zip(logits_a, logits_b)) if comparable else float("nan")
    checks.check(f"{name}: per-step finite logits and FP32 agreement",
                 comparable and all(torch.isfinite(x).all() and torch.isfinite(y).all()
                     and torch.allclose(x, y, rtol=1e-4, atol=1e-5)
                     for x, y in zip(logits_a, logits_b)))
    print(f"Max cache/full logits difference: {error:.8g}")
    print(f"Cached forward trace (length, cache): {trace_b}")
    print(f"Generated IDs: {new_b}")
    return new_b


def verify_generation(checks, model, short_ids, long_ids, forbidden):
    capacity = model.config.context_length
    verify_case(checks, model, short_ids, 16, forbidden, "Short prompt")
    verify_case(checks, model, long_ids[:capacity - 2], 6, forbidden, "Window overflow")
    verify_case(checks, model, long_ids[:capacity + 8], 6, forbidden, "Long prompt")
    # 随机采样的复现只要求同设备、同路径、同配置、同 seed。
    for_cache = dict(max_new_tokens=16, greedy=False, temperature=0.8,
                     top_k=20, forbidden_token_ids=forbidden, seed=42, use_kv_cache=True)
    a = generate_token_ids(model, short_ids, **for_cache)
    b = generate_token_ids(model, short_ids, **for_cache)
    checks.check("Seeded top-k sampling reproducible", a == b and len(a[1]) == 16)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed_generation(model, ids, count, forbidden, cache):
    device = next(model.parameters()).device
    synchronize(device)
    start = perf_counter()
    with closing(stream_token_ids(model, ids, max_new_tokens=count, greedy=True,
                                  forbidden_token_ids=forbidden, use_kv_cache=cache)) as tokens:
        first = next(tokens)
        synchronize(device)
        first_time = perf_counter()
        result = [first, *tokens]
    synchronize(device)
    end = perf_counter()
    return result, first_time - start, end - first_time, end - start


def benchmark(model, ids, forbidden, repeats):
    """端到端 Token 流计时，不含加载、编码和解码文本。"""
    count = 32
    # 确保整个 benchmark 在 Cache 容量以内，不混入窗口回退开销。
    assert len(ids) + count <= model.config.context_length
    results = {False: [], True: []}
    for cache in results:
        for _ in range(2):
            timed_generation(model, ids, count, forbidden, cache)
    # 交替计时，降低运行顺序偏差；不安装 Forward Hook。
    for _ in range(repeats):
        for cache in results:
            results[cache].append(timed_generation(model, ids, count, forbidden, cache))
    print(f"\nPerformance diagnostic: prompt={len(ids)}, generated={count}, warmup=2, repeats={repeats}")
    print("Mode       | TTFT ms | Later ms/token | Total ms | tokens/s")
    totals = {}
    for cache, rows in results.items():
        first = median(r[1] for r in rows)
        later = median(r[2] for r in rows)
        total = median(r[3] for r in rows)
        totals[cache] = total
        print(f"{'KV Cache' if cache else 'No Cache':10} | {first*1000:7.3f} | "
              f"{later*1000/(count-1):14.3f} | {total*1000:8.3f} | {count/total:8.2f}")
    print(f"End-to-end speedup (no cache / cache): {totals[False]/totals[True]:.3f}x")
    print("Timing is diagnostic only; small models may be slower with cache.")


def main():
    from Step05_inference_pipeline.inference00_config import InferenceConfig
    from Step05_inference_pipeline.inference04_engine import InferenceEngine

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["both", "cpu", "cuda"], default="both")
    parser.add_argument("--version", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--tokenizer-path", type=Path, default=TOKENIZER)
    args = parser.parse_args()
    if args.version <= 0 or args.repeats <= 0:
        parser.error("version and repeats must be positive")
    if args.device in ("both", "cuda") and not torch.cuda.is_available():
        parser.error("CUDA unavailable; use --device cpu for CPU-only verification")
    devices = ["cpu", "cuda"] if args.device == "both" else [args.device]
    torch.set_num_threads(1)
    start = perf_counter()
    path = (args.checkpoint_dir or CHECKPOINT_ROOT / f"v{args.version:03d}") / "checkpoint_step_200.pt"
    tokenizer_path = args.tokenizer_path
    before = {p: fingerprint(p) for p in (tokenizer_path, path)}
    checks = Checks()
    print("=== Step05 - Real Generation / KV Cache Verification ===")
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
        model, tokenizer = engine.model, engine.tokenizer
        checks.check("Loaded step 200 and accepted model configuration",
                     engine.checkpoint_step == 200 and model.config.context_length == 128
                     and model.config.vocab_size == 1024 and not model.training)
        short_ids = tokenizer.encode(PROMPT, prepend="<|bos|>")
        long_ids = tokenizer.encode((PROMPT + ". ") * 64, prepend="<|bos|>")
        forbidden = list(tokenizer.special_token_to_id.values())
        verify_generation(checks, model, short_ids, long_ids, forbidden)
        # 验证统一文本接口实际返回的续写与底层 Token 接口一致。
        _, ids = generate_token_ids(model, short_ids, max_new_tokens=16, greedy=True,
                                    forbidden_token_ids=forbidden, use_kv_cache=True)
        text = engine.generate(PROMPT, max_new_tokens=16, greedy=True,
                               include_prompt=False, use_kv_cache=True)
        checks.check("Engine continuation matches generated token decoding", text == tokenizer.decode(ids))
        print(f"Prompt: {PROMPT!r}\nContinuation: {text!r}")
        benchmark(model, long_ids[:64], forbidden, args.repeats)
    checks.check("Original tokenizer and checkpoint unchanged",
                 all(fingerprint(p) == digest for p, digest in before.items()))
    print(f"\nChecks: {checks.passed}/{checks.total} passed")
    print(f"Elapsed: {perf_counter()-start:.2f}s")
    print(f"Generation / KV Cache Verification: {'PASSED' if checks.passed == checks.total else 'FAILED'}")
    raise SystemExit(0 if checks.passed == checks.total else 1)


if __name__ == "__main__":
    main()
