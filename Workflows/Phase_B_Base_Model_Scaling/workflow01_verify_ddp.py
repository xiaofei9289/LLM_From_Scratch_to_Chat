"""B06.3 / B06.10：微型 GPT 的 DDP 与优化器语义验证。"""
import argparse
import os
from dataclasses import replace

import torch
import torch.distributed as dist
from torch.utils.data import TensorDataset

from Step02_data.data06_data_loader import build_cyclic_dataloader
from Step03_model.model00_configure.model00_config import BaseModelConfig
from Step03_model.model03_GPT_model.gpt_model import GPT
from Step04_training_pipeline.pipeline09_parallelism.parallel01_configure import ParallelConfig
from Step04_training_pipeline.pipeline09_parallelism.parallel02_runtime import initialize_parallel, cleanup_parallel
from Step04_training_pipeline.pipeline09_parallelism.parallel03_data_parallel import wrap_data_parallel
from Step04_training_pipeline.pipeline01_configure import TrainingConfig
from Step04_training_pipeline.pipeline03_optimizer import build_optimizers
from Step04_training_pipeline.pipeline04_scheduler import get_lr_multiplier
from Step04_training_pipeline.pipeline07_trainer import Trainer
from Step04_training_pipeline.pipeline08_pretrain import set_seed


def cpu_state(value):
    """仅用于微型验证模型；将 optimizer state 转到 CPU 后进行通信。"""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: cpu_state(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_state(item) for item in value)
    return value


def assert_state_equal(actual, expected):
    """同一 DP 组内要求状态完全一致，包括非 Tensor 元数据。"""
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_state_equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            assert_state_equal(a, b)
    else:
        assert actual == expected


def assert_optimizer_replicas(trainer, group, dp):
    # 只比较微型 GPT 的状态，不在正式训练循环加入额外通信。
    for optimizer in trainer.optimizers.values():
        assert optimizer.state
        for state in optimizer.state.values():
            for value in state.values():
                if isinstance(value, torch.Tensor) and value.is_floating_point():
                    assert value.dtype == torch.float32
                    assert torch.isfinite(value).all()
        if dp > 1:
            local = cpu_state(optimizer.state_dict())
            peers = [None] * dp
            dist.all_gather_object(peers, local, group=group)
            for peer in peers:
                assert_state_equal(local, peer)


def verify_ddp(runtime, precision="fp32", bucket_view=False, gradient_communication="fp32"):
    dp = runtime.config.dp_size
    model_config = BaseModelConfig(vocab_size=32, context_length=8,
                                  d_model=32, n_layers=2, n_heads=4,
                                  n_kv_heads=2, d_ff=64)
    config = TrainingConfig(micro_batch_size=2, gradient_accumulation_steps=2,
                            max_steps=3, warmup_steps=1, tokenizer_path=None, grad_clip=0.05,
                            precision=precision, gradient_as_bucket_view=bucket_view,
                            gradient_communication=gradient_communication)
    rows = torch.randint(32, (19, 9), generator=torch.Generator().manual_seed(7))
    dataset = TensorDataset(rows[:, :-1], rows[:, 1:])

    # 单设备基准消费同一个全局样本序列。
    set_seed(42)
    reference = GPT(model_config).to(runtime.device)
    ref_config = replace(config, gradient_accumulation_steps=2 * dp,
                         gradient_communication="fp32")
    baseline = Trainer(reference, build_cyclic_dataloader(dataset, 2), None,
                       build_optimizers(reference, ref_config), ref_config)

    # 故意使用不同初始化种子，检验 DDP 广播。
    set_seed(42 + runtime.rank)
    raw_model = GPT(model_config).to(runtime.device)
    model = wrap_data_parallel(raw_model, runtime, gradient_as_bucket_view=bucket_view,
                               gradient_communication=gradient_communication)
    for actual, expected in zip(raw_model.parameters(), reference.parameters()):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert raw_model.lm_head.weight is raw_model.embedding.embedding.weight

    trainer = Trainer(model, build_cyclic_dataloader(dataset, 2,
                      rank=runtime.dp_rank, world_size=dp), None,
                      build_optimizers(raw_model, config), config)
    sync_flags = []
    if dp > 1:
        model.register_forward_pre_hook(
            lambda module, inputs: sync_flags.append(module.require_backward_grad_sync)
        )

    # Step pre-hook 记录实际 optimizer.step 调用时的 LR 与 Global Step。
    updates = []
    for name, optimizer in trainer.optimizers.items():
        optimizer.register_step_pre_hook(
            lambda opt, args, kwargs, name=name: updates.append(
                (name, trainer.global_step, tuple(g["lr"] for g in opt.param_groups))
            )
        )

    # BF16 与不同累积顺序存在舍入差异；同一 DDP 组仍要求完全一致。
    grad_rtol, grad_atol = (2e-2, 3e-4) if precision == "bf16" else (2e-3, 2e-5)
    param_rtol, param_atol = (3e-2, 5e-4) if precision == "bf16" else (2e-2, 3e-4)
    if gradient_communication == "bf16":
        grad_rtol, grad_atol = 3e-2, 5e-4
        param_rtol, param_atol = 4e-2, 7e-4
    for step in range(config.max_steps):
        expected = baseline.train_step()
        actual = trainer.train_step()
        assert trainer.global_step == step + 1
        assert actual["grad_norm"] > config.grad_clip  # 确保确实发生裁剪
        clipped_norm = torch.linalg.vector_norm(torch.stack([
            p.grad.norm() for p in raw_model.parameters() if p.grad is not None
        ]))
        torch.testing.assert_close(clipped_norm.item(), config.grad_clip, rtol=1e-4, atol=1e-6)
        if step == 0:
            torch.testing.assert_close(actual["grad_norm"], expected["grad_norm"],
                                       rtol=grad_rtol, atol=grad_atol)
        multiplier = get_lr_multiplier(step, config)
        for name, base_lr in (("adamw", config.learning_rate), ("muon", config.muon_learning_rate)):
            observed = [entry for entry in updates if entry[0] == name and entry[1] == step]
            assert len(observed) == 1
            assert observed[0][2] == (base_lr * multiplier,) * len(trainer.optimizers[name].param_groups)
            assert actual[f"{name}_lr"] == base_lr * multiplier
        assert len(updates) == 2 * (step + 1)
        assert_optimizer_replicas(trainer, runtime.mesh["dp"].get_group() if dp > 1 else None, dp)
        torch.testing.assert_close(actual["train_loss"], expected["train_loss"], rtol=2e-3, atol=2e-4)
        # Muon 内部正交化及浮点归约顺序可能带来舍入差异。
        for param, ref in zip(raw_model.parameters(), reference.parameters()):
            if step == 0:
                torch.testing.assert_close(param.grad, ref.grad, rtol=grad_rtol, atol=grad_atol)
            torch.testing.assert_close(param, ref, rtol=param_rtol, atol=param_atol)
            if dp > 1:
                peers = [torch.empty_like(param) for _ in range(dp)]
                dist.all_gather(peers, param.detach(), group=runtime.mesh["dp"].get_group())
                for peer in peers:
                    torch.testing.assert_close(param, peer, rtol=0, atol=0)
                dist.all_gather(peers, param.grad.detach(), group=runtime.mesh["dp"].get_group())
                for peer in peers:
                    torch.testing.assert_close(param.grad, peer, rtol=0, atol=0)
        if runtime.is_main:
            print(f"Step {step + 1}: DDP loss={actual['train_loss']:.6f}, reference={expected['train_loss']:.6f}", flush=True)
    if dp > 1:
        assert sync_flags == [False, True] * config.max_steps
    if runtime.is_main:
        print("DDP verification passed.", flush=True)
        print("Distributed optimizer semantics verification passed.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--bucket-view", action="store_true")
    parser.add_argument("--gradient-communication", choices=["fp32", "bf16"], default="fp32")
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = ParallelConfig(world_size=int(os.environ.get("WORLD_SIZE", "1")))
    runtime = initialize_parallel(config, args.device)
    try:
        verify_ddp(runtime, args.precision, args.bucket_view, args.gradient_communication)
    finally:
        cleanup_parallel()


if __name__ == "__main__":
    main()
