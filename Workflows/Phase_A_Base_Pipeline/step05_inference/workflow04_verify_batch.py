"""Step05.7：真实模型同 Prompt 批量生成、Cache 复制与吞吐量验证。"""

import argparse
import hashlib
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch

from Step05_inference_pipeline import inference03_generator as generator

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


def traced_batch(model, ids, batch, count, forbidden, use_cache):
    """观察真实 Forward 和 Cache 复制，不修改生成逻辑。"""
    trace, logits, prefix = [], [], []
    replicated = []

    def before(module, args, kwargs):
        cache = kwargs.get("kv_cache")
        b, t = args[0].shape
        trace.append((b, t, cache is not None))
        # 第一次 Batch Decode 之前，Cache 应已从 B=1 复制至 B=batch。
        if len(trace) == 2 and cache is not None:
            replicated.append(len(cache) == len(prefix) == model.config.n_layers
                and all(c.length == len(ids) and c.key.shape[0] == batch
                        and c.value.shape[0] == batch
                        and c.key.stride(0) > 0 and c.value.stride(0) > 0
                        and torch.equal(c.key[:, :, :c.length], k.expand_as(c.key[:, :, :c.length]))
                        and torch.equal(c.value[:, :, :c.length], v.expand_as(c.value[:, :, :c.length]))
                        for c, (k, v) in zip(cache, prefix)))

    def after(module, args, kwargs, output):
        logits.append(output[:, -1, :].detach().cpu())
        cache = kwargs.get("kv_cache")
        if len(trace) == 1 and cache is not None:
            prefix.extend((c.key[:, :, :c.length].clone(), c.value[:, :, :c.length].clone())
                          for c in cache)

    pre = model.register_forward_pre_hook(before, with_kwargs=True)
    post = model.register_forward_hook(after, with_kwargs=True)
    try:
        result = generator.generate_batch_token_ids(model, ids, num_samples=batch,
            max_new_tokens=count, greedy=True, forbidden_token_ids=forbidden,
            use_kv_cache=use_cache)
    finally:
        pre.remove()
        post.remove()
    return result, trace, logits, replicated


def expected_trace(length, batch, count, capacity, cache):
    return [(1, min(length, capacity), cache and length <= capacity)] + [
        (batch, 1, True) if cache and length + i <= capacity
        else (batch, min(length + i, capacity), False) for i in range(1, count)]


def verify_case(checks, model, ids, count, forbidden, name, batch=4):
    original = ids.copy()
    cap = model.config.context_length
    options = dict(max_new_tokens=count, greedy=True, forbidden_token_ids=forbidden)
    single = generator.generate_token_ids(model, ids, use_kv_cache=False, **options)
    a, trace_a, logits_a, _ = traced_batch(model, ids, batch, count, forbidden, False)
    b, trace_b, logits_b, copied = traced_batch(model, ids, batch, count, forbidden, True)
    columns = list(generator.stream_batch_token_ids(model, ids, num_samples=batch,
                    use_kv_cache=True, **options))
    expected = ([single[0]] * batch, [single[1]] * batch)
    same = (a == b == expected and len(single[1]) == count and ids == original
            and columns == [[token] * batch for token in single[1]])
    print(f"\n{name}: prompt={len(ids)} | batch={batch} | new tokens={count}")
    checks.check(f"{name}: serial / batch / cache / stream token IDs agree", same)
    expect_copy = len(ids) + 1 <= cap and count > 1 and batch > 1
    checks.check(f"{name}: single prefill, batch decode, cache replication / fallback",
                 trace_a == expected_trace(len(ids), batch, count, cap, False)
                 and trace_b == expected_trace(len(ids), batch, count, cap, True)
                 and copied == ([True] if expect_copy else []))
    comparable = same and len(logits_a) == len(logits_b) == count
    error = max((x-y).abs().max().item() for x,y in zip(logits_a, logits_b)) if comparable else float("nan")
    checks.check(f"{name}: finite and matching per-step logits",
                 comparable and all(torch.isfinite(x).all() and torch.isfinite(y).all()
                 and torch.allclose(x, y, rtol=1e-4, atol=1e-5) for x,y in zip(logits_a, logits_b)))
    print(f"Cached forward trace (batch, length, cache): {trace_b}")
    print(f"Max cache/full logits difference: {error:.8g}")


def verify_seed_and_eos(checks, model, ids, forbidden, eos):
    device = next(model.parameters()).device
    before = torch.get_rng_state().clone()
    cuda_before = torch.cuda.get_rng_state(device).clone() if device.type == "cuda" else None
    opts = dict(num_samples=4, max_new_tokens=16, greedy=False, temperature=0.8,
                top_k=20, seed=42, forbidden_token_ids=forbidden, use_kv_cache=True)
    a = generator.generate_batch_token_ids(model, ids, **opts)
    b = generator.generate_batch_token_ids(model, ids, **opts)
    checks.check("Seeded batch reproducibility and global RNG isolation",
                 a == b and all(len(row) == 16 for row in a[1])
                 and torch.equal(before, torch.get_rng_state())
                 and (cuda_before is None or torch.equal(cuda_before, torch.cuda.get_rng_state(device))))
    print(f"Distinct sampled continuations: {len(set(map(tuple, a[1])))}/4 (diagnostic)")
    # 用受控采样覆盖不易自然出现的独立 EOS。真实模型 Forward 保持不变。
    allowed = [i for i in range(model.config.vocab_size) if i not in forbidden and i != eos][:3]
    x, y, z = allowed
    for cache in (False, True):
        sizes = []
        draws = iter([[eos, x, y], [eos, z], [eos]])
        def scripted(logits, **kwargs):
            sizes.append(logits.shape[0])
            return next(draws)
        with patch.object(generator, "sample_next_tokens", scripted):
            columns = list(generator.stream_batch_token_ids(model, ids, num_samples=3,
                           max_new_tokens=6, eos_token_id=eos, use_kv_cache=cache))
        draws = iter([[eos, x, y], [eos, z], [eos]])
        with patch.object(generator, "sample_next_tokens", scripted):
            full, new = generator.generate_batch_token_ids(model, ids, num_samples=3,
                        max_new_tokens=6, eos_token_id=eos, use_kv_cache=cache)
        checks.check(f"Independent EOS, active rows and clean output (cache={cache})",
                     columns == [[None, x, y], [None, None, z]]
                     and sizes == [3,2,1,3,2,1] and new == [[],[x],[y,z]]
                     and full == [ids + row for row in new])
        print(f"Active rows: {sizes[:3]} | returned lengths: {[len(row) for row in new]}")


def verify_engine(checks, engine):
    opts = dict(max_new_tokens=16, greedy=True, stop_at_eos=False, use_kv_cache=True)
    checks.check("Engine batch text equals single generation (both prompt modes)",
                 all(engine.generate_batch(PROMPT, num_samples=4, include_prompt=include, **opts)
                     == [engine.generate(PROMPT, include_prompt=include, **opts)] * 4
                     for include in (False, True)))
    rows = [engine.tokenizer.encode_ordinary(text) for text in ("hello", "你好🙂", "")]
    checks.check("Native batch decode equals individual decode",
                 engine.tokenizer.decode_batch(rows) == [engine.tokenizer.decode(row) for row in rows])
    calls = []
    handle = engine.model.register_forward_hook(lambda *args: calls.append(1))
    try:
        empty = engine.generate_batch(PROMPT, num_samples=4, max_new_tokens=0, include_prompt=False)
        full = engine.generate_batch(PROMPT, num_samples=4, max_new_tokens=0, include_prompt=True)
        checks.check("Zero batch generation returns correct text without forward",
                     empty == [""]*4 and full == [PROMPT]*4 and not calls)
    finally:
        handle.remove()


def benchmark(model, ids, forbidden, repeats):
    """同工作量比较串行和批量；计时不安装 Hook、不含编解码。"""
    device = next(model.parameters()).device
    count = 32
    assert len(ids) + count <= model.config.context_length
    opts = dict(max_new_tokens=count, greedy=True, forbidden_token_ids=forbidden)
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    def run(batch, mode):
        sync()
        start = perf_counter()
        if mode == "serial/cache":
            new = [generator.generate_token_ids(model, ids, use_kv_cache=True, **opts)[1]
                   for _ in range(batch)]
        else:
            _, new = generator.generate_batch_token_ids(model, ids, num_samples=batch,
                     use_kv_cache=mode == "batch/cache", **opts)
        sync()
        elapsed = perf_counter() - start
        assert len(new) == batch and all(len(row) == count for row in new)
        return elapsed
    modes = ("serial/cache", "batch/no cache", "batch/cache")
    print(f"\nPerformance diagnostic: prompt={len(ids)}, new={count}/row, warmup=2, repeats={repeats}")
    print("B | Mode           | Total ms | All tokens/s | Speedup vs serial/cache")
    for batch in (1,2,4,8):
        times = {mode: [] for mode in modes}
        for mode in modes:
            for _ in range(2):
                run(batch, mode)
        for _ in range(repeats):
            for mode in modes:
                times[mode].append(run(batch, mode))
        baseline = median(times[modes[0]])
        for mode in modes:
            elapsed = median(times[mode])
            print(f"{batch} | {mode:14} | {elapsed*1000:8.3f} | {batch*count/elapsed:12.2f} | {baseline/elapsed:8.3f}x")
    print("Timing is diagnostic only; throughput is aggregate across all samples.")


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
    print("=== Step05 - Real Batch Generation Verification ===")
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
                     and model.config.vocab_size == 1024 and not model.training
                     and next(model.parameters()).device.type == device
                     and next(model.parameters()).dtype == torch.float32)
        ids = tokenizer.encode(PROMPT, prepend="<|bos|>")
        long_ids = tokenizer.encode((PROMPT + ". ") * 64, prepend="<|bos|>")
        forbidden = list(tokenizer.special_token_to_id.values())
        # 当前词表没有 <|eos|>；仅在受控测试中借用 assistant_end 作为停止 ID。
        eos = tokenizer.special_token_to_id["<|assistant_end|>"]
        print(f"Controlled stop ID: {eos} (<|assistant_end|>; test only)")
        cap = model.config.context_length
        verify_case(checks, model, ids, 16, forbidden, "Short prompt")
        verify_case(checks, model, long_ids[:cap-2], 6, forbidden, "Window overflow")
        verify_case(checks, model, long_ids[:cap+8], 6, forbidden, "Long prompt")
        verify_seed_and_eos(checks, model, ids, forbidden, eos)
        verify_engine(checks, engine)
        benchmark(model, long_ids[:64], forbidden, args.repeats)
    checks.check("Original tokenizer and checkpoint unchanged",
                 all(fingerprint(p) == digest for p,digest in before.items()))
    print(f"\nChecks: {checks.passed}/{checks.total} passed")
    print(f"Elapsed: {perf_counter()-start:.2f}s")
    print(f"Batch Generation Verification: {'PASSED' if checks.passed == checks.total else 'FAILED'}")
    raise SystemExit(0 if checks.passed == checks.total else 1)


if __name__ == "__main__":
    main()
