from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
from Step02_data.data09_dataset_manifest import dataset_fingerprint
"""Step04 真实语料预训练验收：复用 Step01/02 产物，验证实际训练入口。"""

import argparse
import csv
import json
import math
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch

from Step03_model.model00_configure.model00_config import BaseModelConfig
from Step03_model.model03_GPT_model.gpt_model import GPT
from Step04_training_pipeline.pipeline01_configure import TrainingConfig
from Step04_training_pipeline.pipeline05_checkpoint import (
    tokenizer_fingerprint,
)
from Step04_training_pipeline.pipeline06_evaluator import evaluate
from Step04_training_pipeline.pipeline09_parallelism.parallel02_runtime import get_device, set_seed
from Step04_training_pipeline.pipeline08_pretrain import (
    build_dataloaders, run_pretraining,
)

ROOT = Path(__file__).resolve().parents[3]
TOKENIZER_PATH = ROOT / "outputs/verification/step01/tokenizer.json"
DATASET_DIR = ROOT / "outputs/verification/step02/v002"
OUTPUT_ROOT = ROOT / "outputs/verification/step04"
EXPECTED_COUNTS = {"train": (1000, 183024, 1429), "val": (100, 18809, 146)}
MAX_STEPS = 200
INTERVAL = 50


def check(name, ok):
    """验收失败立即停止，避免使用不合格的上游产物。"""
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    if not ok:
        raise ValueError(f"Verification failed: {name}")


def evaluate_model(model, loader, device, config):
    return evaluate(model, loader, device, max_batches=config.eval_batches)


def verify(device_name, version, dataset_dir=DATASET_DIR, tokenizer_path=TOKENIZER_PATH, expected_sha256=None):
    start = perf_counter()
    device = get_device(device_name)
    output = OUTPUT_ROOT / f"v{version:03d}"  # 每次使用独立目录
    print("=== Step04 - Real Corpus Pretraining Verification ===")
    print(f"Tokenizer: {tokenizer_path}\nDataset: {dataset_dir}\nOutput: {output}")
    print(f"Device: {device} | PyTorch: {torch.__version__}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")

    # 1. 复用已经验收的 Tokenizer 和 Dataset，不重新生成。
    data, fingerprint = ByteLevelBPETokenizer.read_file(tokenizer_path)
    vocab_size = len(data["ranks"]) + len(data["special_token_to_id"])
    check("Step01 verified tokenizer identity and vocabulary size",
          (expected_sha256 is None or fingerprint == expected_sha256) and vocab_size == 1024)
    metadata = {split: json.loads((dataset_dir / f"{split}.meta.json").read_text(encoding="utf-8"))
                for split in EXPECTED_COUNTS}
    check("Published dataset and both tokenizer fingerprints",
          (dataset_dir / "_SUCCESS").is_file()
          and all(m["tokenizer_sha256"] == fingerprint for m in metadata.values()))
    data_hash = dataset_fingerprint(dataset_dir, include_validation=True)

    model_config = BaseModelConfig(vocab_size=vocab_size, context_length=128,
                                   d_model=64, n_layers=2, n_heads=4, n_kv_heads=2,
                                   d_ff=128, mlp_type="swiglu", tie_weights=True)
    train_config = TrainingConfig(
        micro_batch_size=4, gradient_accumulation_steps=2, max_steps=MAX_STEPS,
        learning_rate=0.003, muon_learning_rate=0.003, warmup_steps=min(10, MAX_STEPS - 1),
        min_lr_ratio=0.1, device=str(device), precision="fp32", seed=42,
        eval_interval=INTERVAL, eval_batches=37, checkpoint_interval=INTERVAL,
        checkpoint_dir=str(output), tokenizer_path=str(tokenizer_path), log_interval=20,
    )
    # 创建独立版本目录；不覆盖已有验收 Checkpoint。
    output.mkdir(parents=True, exist_ok=False)

    # 2. 使用与正式入口相同的模型初始化和 DataLoader，获得 Step 0 基准。
    set_seed(train_config.seed)
    train_loader, val_loader = build_dataloaders(dataset_dir, dataset_dir / "indices",
                                                 model_config, train_config, num_workers=0)
    counts = {split: (len(loader.dataset.corpus), loader.dataset.corpus.num_tokens,
                      len(loader.dataset))
              for split, loader in (("train", train_loader), ("val", val_loader))}
    check("Train / validation counts match accepted dataset", counts == EXPECTED_COUNTS)
    model = GPT(model_config).to(device)
    initial_weights = {name: tensor.detach().cpu().clone()
                       for name, tensor in model.named_parameters()}
    baseline = evaluate_model(model, val_loader, device, train_config)
    check("Initial validation loss and PPL are finite",
          all(math.isfinite(v) for v in baseline.values()))
    print(f"Step 0 | Val Loss: {baseline['val_loss']:.6f} | PPL: {baseline['perplexity']:.6f}")
    tokens_per_step = 4 * 2 * model_config.context_length
    print(f"Effective batch: 8 | Tokens/step: {tokens_per_step:,} | Planned tokens: {MAX_STEPS * tokens_per_step:,}")
    del model, train_loader

    # 3. 调用真正的预训练入口，不复制 Trainer 的训练循环。
    print("\n--- Run pretraining ---")
    run_pretraining(model_config, train_config, dataset_dir, num_workers=0)

    # 4. 从磁盘读取真实 Checkpoint，并在同一完整验证集上重新评估。
    steps = sorted(set(range(INTERVAL, MAX_STEPS + 1, INTERVAL)) | {MAX_STEPS})
    expected_files = {f"checkpoint_step_{step}.pt" for step in steps}
    check("Expected checkpoint files published without temporary files",
          {p.name for p in output.glob("*.pt")} == expected_files
          and not list(output.glob("*.tmp")))
    model = GPT(model_config).to(device)
    history = [{"step": 0, **baseline}]
    states_ok = True
    config_ok = True
    weights_ok = True
    for step in steps:
        checkpoint = torch.load(output / f"checkpoint_step_{step}.pt",
                                map_location="cpu", weights_only=True)
        config_ok &= (checkpoint["global_step"] == step
                      and checkpoint["model_config"] == asdict(model_config)
                      and checkpoint["training_config"] == asdict(train_config)
                      and checkpoint["dataset_sha256"] == data_hash
                      and checkpoint["tokenizer_sha256"] == fingerprint
                      and checkpoint["world_size"] == 1)
        states_ok &= (set(checkpoint["optimizers"]) == {"muon", "adamw"}
                      and all(opt["state"] for opt in checkpoint["optimizers"].values())
                      and set(checkpoint["rank_rng_states"][0]) == {"python", "numpy", "torch", "cuda"})
        weights_ok &= all(torch.isfinite(t).all().item() for t in checkpoint["model"].values())
        model.load_state_dict(checkpoint["model"], strict=True)
        metrics = evaluate_model(model, val_loader, device, train_config)
        history.append({"step": step, **metrics})
        print(f"Reloaded step {step} | Val Loss: {metrics['val_loss']:.6f} | PPL: {metrics['perplexity']:.6f}")
    check("Checkpoint steps, configurations, fingerprints and data schedule", config_ok)
    check("Checkpoint contains populated optimizer states and RNG state", states_ok)
    check("Checkpoint weights are finite and final parameters changed",
          weights_ok and any(not torch.equal(t.detach().cpu(), initial_weights[name])
                             for name, t in model.named_parameters()))
    final = history[-1]
    check("All validation metrics finite and final loss lower than initial",
          all(math.isfinite(row[key]) for row in history for key in ("val_loss", "perplexity"))
          and final["val_loss"] < baseline["val_loss"])
    check("Original tokenizer and dataset fingerprints unchanged",
          tokenizer_fingerprint(tokenizer_path) == fingerprint
          and dataset_fingerprint(dataset_dir, include_validation=True) == data_hash)

    with (output / "validation.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["step", "val_loss", "perplexity"])
        writer.writeheader()
        writer.writerows(history)
    print(f"\nInitial / final Val Loss: {baseline['val_loss']:.6f} / {final['val_loss']:.6f}")
    print(f"Initial / final PPL: {baseline['perplexity']:.6f} / {final['perplexity']:.6f}")
    print(f"Final checkpoint: {output / f'checkpoint_step_{MAX_STEPS}.pt'}")
    print(f"Checks: 10/10 passed\nElapsed: {perf_counter() - start:.2f}s")
    print("Pretraining Verification: PASSED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--version", type=int, default=1)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--tokenizer-path", type=Path, default=TOKENIZER_PATH)
    parser.add_argument("--expected-tokenizer-sha256", default=None)
    args = parser.parse_args()
    if args.version <= 0:
        parser.error("--version must be positive")
    verify(args.device, args.version, args.dataset_dir, args.tokenizer_path, args.expected_tokenizer_sha256)
