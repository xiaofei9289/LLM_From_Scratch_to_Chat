"""Step05.4：验证真实预训练 Checkpoint 的推理加载，不重新训练模型。"""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch

from Step05_inference_pipeline.inference00_config import InferenceConfig
from Step05_inference_pipeline.inference01_loader import load_for_inference

ROOT = Path(__file__).resolve().parents[3]
TOKENIZER_PATH = ROOT / "outputs/verification/step01/tokenizer.json"
CHECKPOINT_ROOT = ROOT / "outputs/verification/step04"
EXPECTED_TOKENIZER_SHA = "cf0c11bcced4df684f3cf58d63f6b8327ce600bb078a3d31ae15376d79ee6e6e"
STEPS = (50, 100, 150, 200)
PROMPT = "Once upon a time"


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(name, ok):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    if not ok:
        raise ValueError(f"Verification failed: {name}")


@torch.inference_mode()
def verify_checkpoint(path, step, device, tokenizer_path=TOKENIZER_PATH):
    # 1. 读取原始 Checkpoint 作为参考；实际加载交给 Step05 Loader。
    saved = torch.load(path, map_location="cpu", weights_only=True)
    config = InferenceConfig(checkpoint_path=str(path),
                             tokenizer_path=str(tokenizer_path), device=str(device))
    model, tokenizer, loaded_step = load_for_inference(config)
    print(f"\nCheckpoint step {step}: {path.name}")
    check("Restored step, model config and tokenizer identity",
          loaded_step == saved["global_step"] == step
          and asdict(model.config) == saved["model_config"]
          and tokenizer.fingerprint == saved["tokenizer_sha256"] == EXPECTED_TOKENIZER_SHA
          and len(tokenizer.vocab) == model.config.vocab_size == 1024)

    # 2. 验证 eval 模式、设备、精度、模型规模以及权重共享。
    params = list(model.parameters())
    param_count = sum(p.numel() for p in params)
    check("Eval mode, FP32, device, parameter count and weight tying",
          not any(module.training for module in model.modules())
          and all(p.device == device and p.dtype == torch.float32 for p in params)
          and all(b.device == device for b in model.buffers())
          and param_count == 139584
          and model.lm_head.weight is model.embedding.embedding.weight)

    # 3. 逐个比较磁盘权重与实际加载后的权重，不使用浮点容差。
    loaded = model.state_dict()
    check("Every loaded state tensor exactly matches the checkpoint and is finite",
          loaded.keys() == saved["model"].keys()
          and all(t.dtype == saved["model"][name].dtype
                  and torch.equal(t.cpu(), saved["model"][name])
                  and torch.isfinite(t).all().item()
                  for name, t in loaded.items()))

    # 4. 使用真实 Tokenizer 编码 Prompt，验证模型确实可以推理。
    ids = tokenizer.encode(PROMPT, prepend="<|bos|>")
    x = torch.tensor([ids], dtype=torch.long, device=device)
    logits = model(x)
    check("Real prompt round-trip and inference logits",
          tokenizer.decode(ids[1:]) == PROMPT
          and logits.shape == (1, len(ids), 1024)
          and logits.device == device and logits.dtype == torch.float32
          and not logits.requires_grad and torch.isfinite(logits).all().item())
    print(f"Parameters: {param_count:,} | Prompt IDs: {ids}")
    print(f"Logits: {list(logits.shape)} | Range: [{logits.min().item():.6f}, {logits.max().item():.6f}]")


def verify(device_name, version, checkpoint_dir=None, tokenizer_path=TOKENIZER_PATH):
    start = perf_counter()
    directory = checkpoint_dir or CHECKPOINT_ROOT / f"v{version:03d}"
    paths = [directory / f"checkpoint_step_{step}.pt" for step in STEPS]
    print("=== Step05 - Real Checkpoint Loading Verification ===")
    print(f"Tokenizer: {tokenizer_path}\nCheckpoints: {directory}")
    print(f"PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}")

    # 推理只依赖 Tokenizer 和 Checkpoint，不要求训练 Dataset 存在。
    raw = tokenizer_path.read_bytes()
    vocab = json.loads(raw)["vocab"]
    check("Accepted tokenizer identity and contiguous vocabulary",
          hashlib.sha256(raw).hexdigest() == EXPECTED_TOKENIZER_SHA
          and sorted(map(int, vocab)) == list(range(1024)))
    check("All four expected checkpoints exist", all(p.is_file() for p in paths))
    before = {p: fingerprint(p) for p in [tokenizer_path, *paths]}

    if device_name == "both":
        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda:0"))
        else:
            print("CUDA unavailable: CUDA verification not executed.")
    else:
        if device_name == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        devices = [torch.device("cuda:0" if device_name == "cuda" else "cpu")]

    for device in devices:
        print(f"\n--- {device.type.upper()} / FP32 ---")
        if device.type == "cuda":
            print(f"GPU: {torch.cuda.get_device_name(device)}")
        for step, path in zip(STEPS, paths):
            verify_checkpoint(path, step, device, tokenizer_path)

    check("Original tokenizer and checkpoint files unchanged",
          all(fingerprint(p) == digest for p, digest in before.items()))
    total = 3 + len(devices) * len(STEPS) * 4
    print(f"\nChecks: {total}/{total} passed\nElapsed: {perf_counter() - start:.2f}s")
    print("Model Loading Verification: PASSED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["both", "cpu", "cuda"], default="both")
    parser.add_argument("--version", type=int, default=2)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--tokenizer-path", type=Path, default=TOKENIZER_PATH)
    args = parser.parse_args()
    if args.version <= 0:
        parser.error("--version must be positive")
    verify(args.device, args.version, args.checkpoint_dir, args.tokenizer_path)
