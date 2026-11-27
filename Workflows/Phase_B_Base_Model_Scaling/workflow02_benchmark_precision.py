"""合成固定长度样本的性能短测，不保存 Checkpoint，不代替正式数据 Pilot。"""
import argparse
import os
import json
import math
from pathlib import Path
import time
from contextlib import nullcontext

import torch
import torch.distributed as dist
from torch.utils.data import TensorDataset

from Experiment_Settings.config_loader.config_loader import load_experiment, build_model_config, build_parallel_config
from Step02_data.data06_data_loader import build_cyclic_dataloader
from Step03_model.model03_GPT_model.gpt_model import GPT
from Step04_training_pipeline.pipeline01_configure import TrainingConfig
from Step04_training_pipeline.pipeline03_optimizer import build_optimizers
from Step04_training_pipeline.pipeline07_trainer import Trainer
from Step04_training_pipeline.pipeline08_pretrain import set_seed
from Step04_training_pipeline.pipeline09_parallelism.parallel02_runtime import initialize_parallel, cleanup_parallel, deterministic_runtime_state
from Step04_training_pipeline.pipeline09_parallelism.parallel03_data_parallel import wrap_data_parallel, require_ddp


def benchmark(args, settings, runtime):
    model_config = build_model_config(settings)
    device = runtime.device
    dp = runtime.config.dp_size
    config = TrainingConfig(
        micro_batch_size=args.micro_batch_size,
        gradient_accumulation_steps=args.accumulation_steps,
        max_steps=args.warmup + args.steps + int(args.profile), warmup_steps=0,
        precision=args.precision, tokenizer_path=None,
        deterministic=settings["training"].get("deterministic", False),
        gradient_communication=args.gradient_communication,
        **{name: True for name in args.optimize},
    )
    set_seed(42)
    raw_model = GPT(model_config).to(device)
    if config.compile_model:
        raw_model.compile()
    model = wrap_data_parallel(raw_model, runtime,
                               gradient_as_bucket_view=config.gradient_as_bucket_view,
                               gradient_communication=config.gradient_communication)
    rows = torch.randint(model_config.vocab_size,
                         (max(64, dp * config.micro_batch_size), model_config.context_length + 1),
                         generator=torch.Generator().manual_seed(7))
    dataset = TensorDataset(rows[:, :-1], rows[:, 1:])
    loader = build_cyclic_dataloader(dataset, config.micro_batch_size,
                                     rank=runtime.dp_rank, world_size=dp,
                                     num_workers=args.num_workers,
                                     pin_memory=config.pin_memory and device.type == "cuda",
                                     persistent_workers=config.persistent_workers)
    trainer = Trainer(model, loader, None, build_optimizers(raw_model, config), config)
    group = runtime.mesh["dp"].get_group() if dp > 1 else None

    # 先触发编译、分配优化器状态并预热；不将冷启动算入吞吐。
    warmup_start = time.perf_counter()
    for _ in range(args.warmup):
        if not math.isfinite(trainer.train_step()["train_loss"]):
            raise RuntimeError("Nonfinite warmup loss")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if dp > 1:
        dist.barrier(group=group)
    warmup_seconds = time.perf_counter() - warmup_start
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    for _ in range(args.steps):
        metrics = trainer.train_step()
        if not all(math.isfinite(v) for v in metrics.values()):
            raise RuntimeError("Nonfinite benchmark metrics")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    stats = torch.tensor([elapsed, warmup_seconds,
                          torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                          torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0],
                         dtype=torch.float64, device=device)
    if dp > 1:
        dist.all_reduce(stats, op=dist.ReduceOp.MAX, group=group)
    elapsed, warmup_seconds, allocated, reserved = stats.tolist()
    tokens = args.steps * dp * args.micro_batch_size * args.accumulation_steps * model_config.context_length
    if runtime.is_main:
        print(f"Precision={config.precision}; DP={dp}; optimize={args.optimize}; communication={config.gradient_communication}")
        print(f"Tokens/s={tokens/elapsed:.2f}; step_ms={elapsed/args.steps*1000:.2f}; loss={metrics['train_loss']:.6f}")
        if device.type == "cuda":
            print(f"Peak allocated GiB={allocated/2**30:.3f}; peak reserved GiB={reserved/2**30:.3f}")
        print(f"PyTorch={torch.__version__}; CUDA={torch.version.cuda}; matmul_precision={torch.get_float32_matmul_precision()}")
    result = dict(tokens_per_s=tokens/elapsed, step_ms=elapsed/args.steps*1000,
                  loss=metrics['train_loss'], peak_allocated_bytes=int(allocated),
                  peak_reserved_bytes=int(reserved), precision=config.precision, dp=dp,
                  micro_batch_size=args.micro_batch_size, accumulation_steps=args.accumulation_steps,
                  optimize=args.optimize, torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                  matmul_precision=torch.get_float32_matmul_precision(),
                  runtime_policy=deterministic_runtime_state())
    result.update(warmup_steps=args.warmup, measurement_steps=args.steps,
                  warmup_seconds=warmup_seconds, measurement_seconds=elapsed,
                  tokens_per_step=tokens//args.steps, measured_tokens=tokens)
    # 单独 profile 一步，所有 Rank 仍参与训练；不计入上述吞吐。
    if args.profile:
        activities = [torch.profiler.ProfilerActivity.CPU]
        if device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        ctx = torch.profiler.profile(activities=activities) if runtime.is_main else nullcontext()
        with ctx as prof:
            trainer.train_step()
        if runtime.is_main:
            print(prof.key_averages().table(sort_by="self_cuda_time_total" if device.type == "cuda" else "self_cpu_time_total", row_limit=30))
            result['sdpa_events'] = [e.key for e in prof.key_averages() if "attention" in e.key.lower() or "flash" in e.key.lower()]
            print("SDPA events:", result['sdpa_events'])
    if runtime.is_main and args.result_json:
        Path(args.result_json).write_text(json.dumps(result, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="bf16")
    parser.add_argument("--micro-batch-size", type=int, default=1)
    parser.add_argument("--accumulation-steps", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--gradient-communication", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--optimize", action="append", default=[], choices=[
        "compile_model", "native_gqa", "flash_attention", "bf16_residual", "fused_adamw",
        "gradient_as_bucket_view", "pin_memory", "persistent_workers"])
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--result-json")
    args = parser.parse_args()
    if min(args.warmup, args.steps) < 1:
        parser.error("warmup and steps must be positive")
    settings = load_experiment(args.experiment)
    config = build_parallel_config(settings, int(os.environ.get("WORLD_SIZE", "1")))
    require_ddp(config)
    runtime = initialize_parallel(config, args.device,
                                  deterministic=settings["training"].get("deterministic", False))
    try:
        benchmark(args, settings, runtime)
    finally:
        cleanup_parallel()


if __name__ == "__main__":
    main()
