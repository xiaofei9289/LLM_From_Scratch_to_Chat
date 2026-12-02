"""Step04.5：跨进程严格断点续训验证（人工数据，CPU / CUDA FP32）。"""
import argparse
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# CUDA 确定性矩阵计算需要在 CUDA 初始化前设置。
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch.utils.data import TensorDataset

from Step02_data.data06_data_loader import build_cyclic_dataloader, build_dataloader
from Step03_model.model00_configure.model00_config import BaseModelConfig
from Step03_model.model03_GPT_model.gpt_model import GPT
from Step04_training_pipeline.pipeline01_configure import TrainingConfig
from Step04_training_pipeline.pipeline03_optimizer import build_optimizers
from Step04_training_pipeline.pipeline06_evaluator import evaluate
from Step04_training_pipeline.pipeline07_base_trainer import Trainer
from Step04_training_pipeline.pipeline09_parallelism.parallel02_runtime import set_seed
from Step04_training_pipeline.pipeline09_parallelism.parallel02_runtime import configure_deterministic_runtime

SEED = 42
TOTAL_STEPS = 12
SPLIT_STEP = 6
BATCH_SIZE = 2
ACCUMULATION = 2
NUM_SAMPLES = 5
MODULE = "Workflows.Phase_A_Base_Pipeline.step04_training.workflow02_verify_resume"


class RecordedDataset(TensorDataset):
    """记录实际读取的样本 ID；本专项使用 num_workers=0。"""
    def __init__(self, *tensors):
        super().__init__(*tensors)
        self.sample_ids = []

    def __getitem__(self, index):
        self.sample_ids.append(int(index))
        return super().__getitem__(index)


def make_trainer(device, seed):
    set_seed(seed)
    config = TrainingConfig(
        micro_batch_size=BATCH_SIZE, gradient_accumulation_steps=ACCUMULATION,
        max_steps=TOTAL_STEPS, warmup_steps=1, device=device,
        tokenizer_path=None, learning_rate=0.01, muon_learning_rate=0.01, deterministic=True,
        eval_interval=3, eval_batches=3,
    )
    model = GPT(BaseModelConfig(
        vocab_size=16, context_length=4, d_model=16, n_layers=1,
        n_heads=2, n_kv_heads=1, d_ff=32,
    )).to(device)
    rows = torch.tensor([list(range(i, i + 5)) for i in range(NUM_SAMPLES)])
    train = RecordedDataset(rows[:, :-1], rows[:, 1:])
    val = TensorDataset(rows[:, :-1], rows[:, 1:])
    return Trainer(
        model, build_cyclic_dataloader(train, batch_size=BATCH_SIZE, seed=SEED),
        build_dataloader(val, batch_size=BATCH_SIZE),
        build_optimizers(model, config), config,
        dataset_sha256="synthetic-resume-v1",
    )


def rng_probe(device):
    """主动消耗随机数，使 RNG 恢复测试不依赖模型是否含随机层。"""
    result = [random.random(), float(np.random.rand()), torch.rand(3).tolist()]
    if device == "cuda":
        result.append(torch.rand(3, device="cuda").cpu().tolist())
    return result


def run_worker(device, phase, folder):
    """每个 phase 均在全新 Python 进程中执行。"""
    torch.set_num_threads(1)
    configure_deterministic_runtime(True)
    # 恢复进程故意使用另一 Seed，避免重新初始化恰好掩盖恢复错误。
    trainer = make_trainer(device, SEED + 1 if phase == "resume" else SEED)
    if phase == "resume":
        trainer.load_checkpoint(folder / "interrupted_step6.pt")
        trainer.save_checkpoint(folder / "restored_step6.pt")
        torch.save({"step": trainer.global_step,
                    "position": trainer.train_loader.batch_sampler.start_position},
                   folder / "restore_position.pt")

    target = SPLIT_STEP if phase == "interrupted" else TOTAL_STEPS
    trace = []
    dataset = trainer.train_loader.dataset
    while trainer.global_step < target:
        start = len(dataset.sample_ids)
        probe = rng_probe(device)
        metrics = trainer.train_step()
        step = trainer.global_step
        record = {"step": step, "rng": probe, "metrics": metrics,
                  "samples": dataset.sample_ids[start:]}
        if step % trainer.config.eval_interval == 0:
            record["evaluation"] = evaluate(
                trainer.model, trainer.val_loader, device,
                max_batches=trainer.config.eval_batches,
            )
        trace.append(record)
        if step == SPLIT_STEP and phase != "resume":
            trainer.save_checkpoint(folder / f"{phase}_step6.pt")

    if target == TOTAL_STEPS:
        trainer.save_checkpoint(folder / f"{phase}_final.pt")
    torch.save(trace, folder / f"{phase}_trace.pt")
    print(f"{phase}: process={os.getpid()} | final step={trainer.global_step}", flush=True)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def equal(a, b):
    """递归比较模型、优化器和 RNG 状态；Tensor 不使用误差容限。"""
    if type(a) is not type(b):
        return False
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return a == b


def verify(device):
    print(f"\n--- {device.upper()} / FP32 ---", flush=True)
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    with tempfile.TemporaryDirectory(prefix="step04_resume_") as tmp:
        folder = Path(tmp)
        for phase in ("continuous", "interrupted", "resume"):
            subprocess.run([sys.executable, "-m", MODULE, "--device", device,
                            "--phase", phase, "--folder", str(folder)], check=True)

        a6 = load(folder / "continuous_step6.pt")
        b6 = load(folder / "interrupted_step6.pt")
        restored = load(folder / "restored_step6.pt")
        pos = load(folder / "restore_position.pt")
        a12 = load(folder / "continuous_final.pt")
        b12 = load(folder / "resume_final.pt")
        a_trace = load(folder / "continuous_trace.pt")
        b_trace = load(folder / "interrupted_trace.pt") + load(folder / "resume_trace.pt")

        expected_position = SPLIT_STEP * BATCH_SIZE * ACCUMULATION
        expected_samples = [[(step * BATCH_SIZE * ACCUMULATION + i) % NUM_SAMPLES
                             for i in range(BATCH_SIZE * ACCUMULATION)]
                            for step in range(TOTAL_STEPS)]
        def field(trace, name):
            return [row.get(name) for row in trace]

        checks = [
            ("Independent runs agree at interruption", equal(a6, b6)),
            ("Restored model weights", equal(b6["model"], restored["model"])),
            ("Restored Muon + AdamW states", equal(b6["optimizers"], restored["optimizers"])),
            ("Restored Python / NumPy / PyTorch / CUDA RNG state",
             equal(b6["rank_rng_states"], restored["rank_rng_states"])),
            ("Restored global step and cyclic sampler position",
             pos == {"step": SPLIT_STEP, "position": expected_position}
             and restored["global_step"] == SPLIT_STEP),
            ("Actual sample order across all steps", field(a_trace, "samples") == field(b_trace, "samples") == expected_samples),
            ("Random probes and all per-step training / evaluation metrics",
             equal(a_trace, b_trace)),
            ("Final global step and model weights", a12["global_step"] == b12["global_step"] == TOTAL_STEPS
             and equal(a12["model"], b12["model"])),
            ("Final optimizer states and RNG state",
             equal(a12["optimizers"], b12["optimizers"]) and equal(a12["rank_rng_states"], b12["rank_rng_states"])),
        ]
        print(f"Restored step: {pos['step']} | sampler position: {pos['position']}")
        print(f"First resumed sample IDs: {b_trace[SPLIT_STEP]['samples']}")
        print("Step | Continuous loss | Resumed loss | Exact metrics")
        for a, b in zip(a_trace, b_trace):
            print(f"{a['step']:4d} | {a['metrics']['train_loss']:.8f} | "
                  f"{b['metrics']['train_loss']:.8f} | {equal(a, b)}")
        max_diff = max((a12["model"][k] - b12["model"][k]).abs().max().item()
                       for k in a12["model"] if a12["model"][k].is_floating_point())
        print(f"Final model max absolute difference: {max_diff:.9g}")
        # 分项输出 RNG 诊断，不改变原有 9 项验收条件。
        for title, before, after in (
            ("Restored RNG", b6["rank_rng_states"], restored["rank_rng_states"]),
            ("Final RNG", a12["rank_rng_states"], b12["rank_rng_states"]),
        ):
            details = " | ".join(
                f"{key}: {'MATCH' if equal(before[key], after[key]) else 'MISMATCH'}"
                for key in ("python", "numpy", "torch", "cuda")
            )
            print(f"{title}: {details}")
        print(f"Final optimizer states: {'MATCH' if equal(a12['optimizers'], b12['optimizers']) else 'MISMATCH'}")
        for name, ok in checks:
            print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        return [ok for _, ok in checks]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda", "both"], default="both")
    parser.add_argument("--phase", choices=["continuous", "interrupted", "resume"], help=argparse.SUPPRESS)
    parser.add_argument("--folder", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.device != "cpu" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Use --device cpu for CPU-only verification.")
    if args.phase:
        run_worker(args.device, args.phase, args.folder)
        return 0
    start = time.perf_counter()
    print("=== Step04 - Strict Resume Training Verification ===", flush=True)
    print("Same 12-step schedule | Interrupt at step 6 | Fresh Python processes", flush=True)
    results = []
    for device in (["cpu", "cuda"] if args.device == "both" else [args.device]):
        results.extend(verify(device))
    print(f"\nChecks: {sum(results)}/{len(results)} passed")
    print(f"Elapsed: {time.perf_counter() - start:.2f}s")
    print(f"Resume Verification: {'PASSED' if all(results) else 'FAILED'}")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
