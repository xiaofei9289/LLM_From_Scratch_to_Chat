"""Step03 功能验证：复用 Step01/02 验收产物，验证真实 Batch 上的 GPT 计算。"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F

from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
from Step02_data.data03_indexed_corpus import IndexedTokenCorpus
from Step02_data.data05_get_dataset import GPTDataset
from Step02_data.data06_data_loader import build_dataloader
from Step03_model.model00_configure.model00_config import BaseModelConfig
from Step03_model.model01_components.component06_kv_cache import KVCache
from Step03_model.model03_GPT_model.gpt_model import GPT


ROOT = Path(__file__).resolve().parents[3]
TOKENIZER_PATH = ROOT / "outputs/verification/step01/tokenizer.json"
DATASET_DIR = ROOT / "outputs/verification/step02/v002"
SEED = 42
BATCH_SIZE = 4
CONTEXT_LENGTH = 128


def check(results, name, ok):
    ok = bool(ok)
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")


def load_batches(config, results, dataset_dir, expected_sha256):
    """只读取指定的已发布 Dataset，不重新编码或修改磁盘产物。"""
    dataset_dir = Path(dataset_dir)
    published = (dataset_dir / "_SUCCESS").is_file()
    metadata = {
        split: json.loads((dataset_dir / f"{split}.meta.json").read_text(encoding="utf-8"))
        for split in ("train", "val")
    }
    check(results, "Published dataset and both tokenizer fingerprints",
          published and all(meta["tokenizer_sha256"] == expected_sha256
                            for meta in metadata.values()))
    if not all(results):
        return None

    batches = {}
    expected = {"train": (1000, 183024, 1429), "val": (100, 18809, 146)}
    for split in ("train", "val"):
        corpus = IndexedTokenCorpus(dataset_dir / split)
        dataset = GPTDataset(corpus, dataset_dir / "indices", config.context_length, prefix=split)
        x, y = next(iter(build_dataloader(dataset, batch_size=BATCH_SIZE, num_workers=0)))
        print(f"{split}: documents={len(corpus)}, tokens={corpus.num_tokens:,}, samples={len(dataset):,}")
        print(f"  X={list(x.shape)}, Y={list(y.shape)}, dtype={x.dtype}")
        check(results, f"{split}: accepted dataset counts and valid next-token batch",
              (len(corpus), corpus.num_tokens, len(dataset)) == expected[split]
              and x.shape == y.shape == (BATCH_SIZE, CONTEXT_LENGTH)
              and x.dtype == y.dtype == torch.long
              and torch.equal(x[:, 1:], y[:, :-1])
              and all(int(t.min()) >= 0 and int(t.max()) < config.vocab_size for t in (x, y)))
        batches[split] = (x, y)
    return batches


def verify_device(config, batches, device, results):
    print(f"\n--- {device.upper()} / FP32 ---")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    torch.manual_seed(SEED)
    model = GPT(config).to(device=device, dtype=torch.float32)
    parameters = list(model.parameters())
    original = [p.detach().clone() for p in parameters]
    print(f"Parameters: {sum(p.numel() for p in parameters):,}")

    # 1. 用真实 Train Batch 验证 Forward 和 Backward，不创建 Optimizer。
    model.train()
    x, y = (t.to(device) for t in batches["train"])
    logits = model(x)
    shape = (BATCH_SIZE, CONTEXT_LENGTH, config.vocab_size)
    check(results, "Training logits: shape, dtype, device and finite values",
          logits.shape == shape and logits.dtype == torch.float32
          and logits.device.type == device and torch.isfinite(logits).all())
    loss = F.cross_entropy(logits.reshape(-1, config.vocab_size), y.reshape(-1))
    # 独立参考：CE = logsumexp(logits) - 目标 Token 的 logit。
    reference = (logits.detach().logsumexp(dim=-1)
                 - logits.detach().gather(-1, y.unsqueeze(-1)).squeeze(-1)).mean()
    check(results, "Cross-entropy: finite scalar and reference agreement",
          loss.ndim == 0 and torch.isfinite(loss) and loss.item() >= 0
          and torch.allclose(loss.detach(), reference, rtol=1e-5, atol=1e-6))
    loss.backward()
    grads = [p.grad for p in parameters]
    finite_grads = all(g is not None and torch.isfinite(g).all() for g in grads)
    grad_norm = torch.stack([g.detach().float().norm() for g in grads if g is not None]).norm().item()
    check(results, "Backward: every parameter has finite gradient; nonzero global norm",
          finite_grads and 0 < grad_norm < float("inf"))
    check(results, "Backward does not update parameters",
          all(torch.equal(p.detach(), before) for p, before in zip(parameters, original)))
    print(f"Train loss: {loss.item():.6f} | Gradient norm: {grad_norm:.6f}")

    # 2. 用真实 Validation Batch 验证 eval Forward 与 KV Cache。
    model.eval()
    x, y = (t.to(device) for t in batches["val"])
    with torch.inference_mode():
        full = model(x)
        val_loss = F.cross_entropy(full.reshape(-1, config.vocab_size), y.reshape(-1))
        check(results, "Validation logits and loss are finite",
              full.shape == shape and full.dtype == torch.float32
              and full.device.type == device and torch.isfinite(full).all()
              and torch.isfinite(val_loss))
        print(f"Validation loss (untrained model): {val_loss.item():.6f}")

        # 先 Prefill 64 tokens，再单 Token Decode，最后多 Token Decode 到容量上限。
        caches = [KVCache(config.context_length) for _ in range(config.n_layers)]
        prefill = model(x[:, :64], kv_cache=caches)
        single = model(x[:, 64:65], kv_cache=caches)
        chunk = model(x[:, 65:], kv_cache=caches)
        cached = torch.cat((prefill, single, chunk), dim=1)
        max_diff = (full - cached).abs().max().item()
        check(results, "Cached prefill + single/chunk decode matches full forward",
              cached.shape == full.shape and torch.allclose(cached, full, rtol=1e-3, atol=1e-4))
        cache_shape = (BATCH_SIZE, config.n_kv_heads, config.context_length, config.head_dim)
        check(results, "All layer caches: length, storage shape, dtype and device",
              all(c.length == config.context_length and c.key.shape == c.value.shape == cache_shape
                  and c.key.dtype == c.value.dtype == torch.float32
                  and c.key.device.type == c.value.device.type == device for c in caches))
        print(f"Max cache/full logits difference: {max_diff:.8g}")
        print(f"KV Cache per layer: {list(cache_shape)}; length={caches[0].length}")


def _project_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def main(device, dataset_dir=DATASET_DIR, tokenizer_path=TOKENIZER_PATH,
         expected_tokenizer_sha256=None):
    started = perf_counter()
    results = []
    dataset_dir = _project_path(dataset_dir)
    tokenizer_path = _project_path(tokenizer_path)
    print("=== Step03 - GPT Model Functional Verification ===")
    print(f"Tokenizer: {tokenizer_path}\nDataset: {dataset_dir}")
    print(f"Seed: {SEED}\nPyTorch: {torch.__version__}\nCUDA available: {torch.cuda.is_available()}")
    # 本阶段只需要词表大小和身份，不需要重新创建编码器。
    data, fingerprint = ByteLevelBPETokenizer.read_file(tokenizer_path)
    vocab_size = len(data["ranks"]) + len(data["special_token_to_id"])
    check(results, "Step01 verified tokenizer identity and contiguous vocabulary",
          (expected_tokenizer_sha256 is None or fingerprint == expected_tokenizer_sha256) and vocab_size == 1024)
    print(f"Vocabulary size: {vocab_size}\nTokenizer SHA-256: {fingerprint}")
    config = BaseModelConfig(vocab_size=vocab_size, context_length=CONTEXT_LENGTH,
                             d_model=64, n_layers=2, n_heads=4, n_kv_heads=2,
                             d_ff=128, mlp_type="swiglu")
    print(f"Model: {config}")
    if all(results):
        batches = load_batches(config, results, dataset_dir, fingerprint)
        if batches is not None and all(results):
            devices = ["cpu", "cuda"] if device == "both" else [device]
            for name in devices:
                verify_device(config, batches, name, results)
    print(f"\nChecks: {sum(results)}/{len(results)} passed")
    print(f"Elapsed: {perf_counter() - started:.2f}s")
    print(f"Functional Verification: {'PASSED' if all(results) else 'FAILED'}")
    return 0 if all(results) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda", "both"], default="both",
                        help="Default: both CPU and CUDA; CPU-only must be requested explicitly.")
    parser.add_argument("--dataset-dir", default=str(DATASET_DIR),
                        help="Published Step02 dataset directory; relative paths are resolved from the project root.")
    parser.add_argument("--tokenizer-path", default=str(TOKENIZER_PATH),
                        help="Step01 tokenizer JSON path; relative paths are resolved from the project root.")
    parser.add_argument("--expected-tokenizer-sha256", default=None,
                        help="Expected SHA256 of the exact tokenizer JSON file.")
    args = parser.parse_args()
    if args.device in ("cuda", "both") and not torch.cuda.is_available():
        parser.error("CUDA unavailable; use --device cpu for CPU-only verification.")
    if args.expected_tokenizer_sha256 is not None and (len(args.expected_tokenizer_sha256) != 64 or any(
            char not in "0123456789abcdefABCDEF" for char in args.expected_tokenizer_sha256)):
        parser.error("--expected-tokenizer-sha256 must be a 64-character hexadecimal SHA256.")
    raise SystemExit(main(args.device, args.dataset_dir, args.tokenizer_path,
                          args.expected_tokenizer_sha256.lower() if args.expected_tokenizer_sha256 else None))
