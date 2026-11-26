"""B06.10：无需多 GPU 的优化器语义专项测试。"""
from copy import deepcopy

import pytest
import torch
from torch.utils.data import TensorDataset

from Step02_data.data06_data_loader import build_cyclic_dataloader
from Step03_model.model00_configure.model00_config import BaseModelConfig
from Step03_model.model03_GPT_model.gpt_model import GPT
from Step04_training_pipeline.pipeline01_configure import TrainingConfig
from Step04_training_pipeline.pipeline02_loss import compute_loss
from Step04_training_pipeline.pipeline03_optimizer import build_optimizers
from Step04_training_pipeline.pipeline07_trainer import Trainer
from Workflows.Phase_B_Base_Model_Scaling.workflow01_verify_ddp import assert_state_equal


def make_model(tie_weights=True):
    torch.manual_seed(42)
    return GPT(BaseModelConfig(vocab_size=32, context_length=8, d_model=32,
                               n_layers=1, n_heads=4, n_kv_heads=2, d_ff=64,
                               tie_weights=tie_weights))


@pytest.mark.parametrize("tie_weights", [True, False])
def test_optimizer_coverage_with_frozen_parameter(tie_weights):
    model = make_model(tie_weights)
    model.blocks[0].attention.q_proj.weight.requires_grad_(False)
    config = TrainingConfig(tokenizer_path=None)
    optimizers = build_optimizers(model, config)
    groups = {name: [p for group in opt.param_groups for p in group["params"]]
              for name, opt in optimizers.items()}
    ids = [id(p) for params in groups.values() for p in params]
    assert len(ids) == len(set(ids))
    assert set(ids) == {id(p) for p in model.parameters() if p.requires_grad}
    expected_muon = {id(m.weight) for m in model.blocks.modules()
                     if isinstance(m, torch.nn.Linear) and m.weight.requires_grad}
    assert {id(p) for p in groups["muon"]} == expected_muon
    assert all(group["weight_decay"] == (config.weight_decay if p.ndim >= 2 else 0.0)
               for group in optimizers["adamw"].param_groups for p in group["params"])
    assert (model.lm_head.weight is model.embedding.embedding.weight) == tie_weights
    assert ids.count(id(model.embedding.embedding.weight)) == 1


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_optimizer_step_matches_manual_reference(precision):
    """独立展开训练步骤，不调用 Trainer/Scheduler 生成参考更新。"""
    config = TrainingConfig(micro_batch_size=2, gradient_accumulation_steps=2,
                            max_steps=4, warmup_steps=2, min_lr_ratio=0.1,
                            grad_clip=0.05, tokenizer_path=None, precision=precision)
    model = make_model()
    reference = deepcopy(model)
    rows = torch.randint(32, (7, 9), generator=torch.Generator().manual_seed(7))
    dataset = TensorDataset(rows[:, :-1], rows[:, 1:])
    trainer = Trainer(model, build_cyclic_dataloader(dataset, 2), None,
                      build_optimizers(model, config), config)
    ref_opts = build_optimizers(reference, config)
    ref_iter = iter(build_cyclic_dataloader(dataset, 2))
    calls = []
    observed_grads = {}

    # 捕获实际 optimizer.step 的输入；不会修改生产 Trainer。
    def record(name, optimizer):
        calls.append((name, trainer.global_step,
                      [group["lr"] for group in optimizer.param_groups]))
        for group in optimizer.param_groups:
            for p in group["params"]:
                assert p.grad is not None and p.grad.dtype == torch.float32
                observed_grads[id(p)] = p.grad.detach().clone()

    for name, opt in trainer.optimizers.items():
        opt.register_step_pre_hook(lambda opt, args, kwargs, name=name: record(name, opt))

    # warmup 2 步，随后 cosine decay 到 0.1；显式写出参考乘数。
    for step, multiplier in enumerate([0.5, 1.0, 0.55, 0.1]):
        observed_grads.clear()
        reference.zero_grad(set_to_none=True)
        for _ in range(2):
            ids, labels = next(ref_iter)
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=precision == "bf16"):
                loss = compute_loss(reference(ids), labels)
            (loss / 2).backward()
        # 独立计算全局 L2 norm 与裁剪系数（不调用 clip_grad_norm_）。
        grads = [p.grad for p in reference.parameters() if p.grad is not None]
        norm = torch.linalg.vector_norm(torch.stack([g.norm() for g in grads]))
        assert norm.item() > config.grad_clip
        scale = (config.grad_clip / (norm + 1e-6)).clamp(max=1.0)
        for grad in grads:
            grad.mul_(scale)
        expected_grads = [p.grad.detach().clone() for p in reference.parameters()]
        for name, opt in ref_opts.items():
            base_lr = config.learning_rate if name == "adamw" else config.muon_learning_rate
            for group in opt.param_groups:
                group["lr"] = base_lr * multiplier
            opt.step()
        metrics = trainer.train_step()
        assert trainer.global_step == step + 1
        assert metrics["grad_norm"] == pytest.approx(norm.item(), rel=1e-5)
        assert [name for name, _, _ in calls[-2:]] == ["adamw", "muon"]
        assert len(calls) == 2 * (step + 1)
        for name, actual_step, lrs in calls[-2:]:
            base_lr = config.learning_rate if name == "adamw" else config.muon_learning_rate
            assert actual_step == step
            assert lrs == pytest.approx([base_lr * multiplier] * len(lrs))
            assert metrics[f"{name}_lr"] == pytest.approx(base_lr * multiplier)
        for actual, expected, grad in zip(model.parameters(), reference.parameters(), expected_grads):
            assert actual.dtype == torch.float32
            torch.testing.assert_close(observed_grads[id(actual)], grad, rtol=1e-5, atol=1e-7)
            torch.testing.assert_close(actual.grad, expected.grad, rtol=1e-5, atol=1e-7)
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
        for name, optimizer in trainer.optimizers.items():
            expected = ref_opts[name]
            for group_a, group_b in zip(optimizer.param_groups, expected.param_groups):
                assert group_a["lr"] == pytest.approx(group_b["lr"])
            # 仅比较实际优化器持久状态；浮点 LR 比较已单独完成。
            states = optimizer.state_dict()["state"]
            ref_states = expected.state_dict()["state"]
            assert states and states.keys() == ref_states.keys()
            for key, state in states.items():
                assert state.keys() == ref_states[key].keys()
                for field, value in state.items():
                    if isinstance(value, torch.Tensor):
                        if value.is_floating_point():
                            assert value.dtype == torch.float32
                        torch.testing.assert_close(value, ref_states[key][field], rtol=1e-5, atol=1e-7)
                    else:
                        assert value == ref_states[key][field]


def test_replica_comparison_rejects_state_difference():
    """比较器不能把不同 momentum / step / LR 当作一致。"""
    baseline = {"state": {0: {"momentum_buffer": torch.ones(2), "step": torch.tensor(1.)}},
                "param_groups": [{"lr": 0.01, "adjust_lr_fn": "match_rms_adamw"}]}
    assert_state_equal(baseline, deepcopy(baseline))
    for field in ("momentum_buffer", "step", "lr"):
        other = deepcopy(baseline)
        if field == "lr":
            other["param_groups"][0][field] = 0.02
        else:
            other["state"][0][field] += 1
        with pytest.raises(AssertionError):
            assert_state_equal(baseline, other)
