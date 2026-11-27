"""B06.4：微型 GPT 的 DDP 保存与恢复验证，不依赖真实语料。"""
import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset

from Step02_data.data06_data_loader import build_cyclic_dataloader
from Step03_model.model00_configure.model00_config import BaseModelConfig
from Step03_model.model03_GPT_model.gpt_model import GPT
from Step04_training_pipeline.pipeline01_configure import TrainingConfig
from Step04_training_pipeline.pipeline03_optimizer import build_optimizers
from Step04_training_pipeline.pipeline07_trainer import Trainer
from Step04_training_pipeline.pipeline08_pretrain import set_seed
from Step04_training_pipeline.pipeline09_parallelism.parallel01_configure import ParallelConfig
from Step04_training_pipeline.pipeline09_parallelism.parallel02_runtime import initialize_parallel, cleanup_parallel
from Step04_training_pipeline.pipeline09_parallelism.parallel03_data_parallel import wrap_data_parallel


def assert_state_close(actual, expected):
    """递归比较 optimizer/RNG 状态；字符串和整数要求完全相同。"""
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_state_close(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            assert_state_close(a, b)
    elif isinstance(expected, torch.Tensor) and not expected.is_floating_point():
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, (torch.Tensor, float)):
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    else:
        assert actual == expected


def verify_resume(runtime, path, precision, deterministic=False):
    model_config = BaseModelConfig(vocab_size=32, context_length=8, d_model=32,
                                  n_layers=1, n_heads=4, n_kv_heads=2, d_ff=64)
    config = TrainingConfig(micro_batch_size=2, gradient_accumulation_steps=2,
                            max_steps=4, warmup_steps=1, tokenizer_path=None,
                            precision=precision, deterministic=deterministic)
    rows = (torch.arange(19)[:, None] + torch.arange(9)) % 32
    dataset = TensorDataset(rows[:, :-1], rows[:, 1:])

    def make_trainer():
        set_seed(42 + runtime.rank)
        raw = GPT(model_config).to(runtime.device)
        model = wrap_data_parallel(raw, runtime)
        loader = build_cyclic_dataloader(dataset, 2, rank=runtime.dp_rank,
                                        world_size=runtime.config.dp_size)
        return Trainer(model, loader, None, build_optimizers(raw, config), config,
                       dataset_sha256="synthetic-resume-v1")

    def draw_rng():
        return (random.random(), float(np.random.rand()), torch.rand(4),
                torch.rand(4, device=runtime.device).cpu())

    def run_steps(trainer, count):
        batches = []
        hook = trainer.model.register_forward_pre_hook(
            lambda module, inputs: batches.append(inputs[0].detach().cpu().clone())
        )
        try:
            metrics = [trainer.train_step() for _ in range(count)]
        finally:
            hook.remove()
        return metrics, torch.cat(batches)

    baseline = make_trainer()
    run_steps(baseline, 2)
    expected_rng = draw_rng()
    expected_metrics, expected_batches = run_steps(baseline, 2)

    interrupted = make_trainer()
    run_steps(interrupted, 2)
    interrupted.save_checkpoint(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    assert checkpoint["global_step"] == 2
    assert set(checkpoint["model"]) == set(interrupted.raw_model.state_dict())
    assert not path.with_suffix(path.suffix + ".tmp").exists()
    if runtime.config.dp_size > 1:
        assert checkpoint["parallel_topology"]["dp_size"] == runtime.config.dp_size
        assert len(checkpoint["rank_rng_states"]) == runtime.config.dp_size
        assert checkpoint["rank_rng_states"][0]["python"] != checkpoint["rank_rng_states"][1]["python"]

    resumed = make_trainer()
    resumed.load_checkpoint(path)
    assert resumed.global_step == 2
    assert resumed.train_loader.batch_sampler.start_position == 8 * runtime.config.dp_size
    torch.testing.assert_close(resumed.raw_model.state_dict(), interrupted.raw_model.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(draw_rng(), expected_rng, rtol=0, atol=0)
    actual_metrics, actual_batches = run_steps(resumed, 2)
    torch.testing.assert_close(actual_batches, expected_batches, rtol=0, atol=0)
    torch.testing.assert_close(actual_metrics, expected_metrics, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(resumed.raw_model.state_dict(), baseline.raw_model.state_dict(), rtol=1e-4, atol=1e-5)
    for name in resumed.optimizers:
        assert_state_close(resumed.optimizers[name].state_dict(),
                           baseline.optimizers[name].state_dict())
    assert resumed.global_step == baseline.global_step == config.max_steps
    if runtime.is_main:
        print("Distributed resume verification passed.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--deterministic", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = ParallelConfig(world_size=int(os.environ.get("WORLD_SIZE", "1")))
    runtime = initialize_parallel(config, args.device, deterministic=args.deterministic)
    try:
        verify_resume(runtime, args.checkpoint, args.precision, args.deterministic)
    finally:
        cleanup_parallel()


if __name__ == "__main__":
    main()
