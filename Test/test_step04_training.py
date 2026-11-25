"""Step04 验收：人工训练 Batch、小模型、真实 Muon + AdamW。"""

import math
import random

import numpy as np
import pytest
import torch
from torch.utils.data import TensorDataset

from Step02_data.data06_data_loader import build_cyclic_dataloader, build_dataloader
from Step03_model.model00_configure.model00_config import BaseModelConfig
from Step03_model.model03_GPT_model.gpt_model import GPT
from Step04_training_pipeline.pipeline01_configure import TrainingConfig
from Step04_training_pipeline.pipeline02_loss import compute_loss
from Step04_training_pipeline.pipeline03_optimizer import build_optimizers
from Step04_training_pipeline.pipeline04_scheduler import get_lr_multiplier
from Step04_training_pipeline.pipeline06_evaluator import evaluate
from Step04_training_pipeline.pipeline07_trainer import Trainer
from Step04_training_pipeline.pipeline08_pretrain import set_seed


def make_trainer(max_steps=4):
    set_seed(42)
    config = TrainingConfig(
        micro_batch_size=2, gradient_accumulation_steps=2,
        max_steps=max_steps, warmup_steps=1, device="cpu", tokenizer_path=None,
        learning_rate=0.01, muon_learning_rate=0.01,
    )
    model = GPT(BaseModelConfig(
        vocab_size=16, context_length=4, d_model=16, n_layers=1,
        n_heads=2, n_kv_heads=1, d_ff=32,
    ))
    # 5 个样本不能被 batch_size 整除，检验跨轮读取与恢复位置。
    rows = torch.tensor([[i, i + 1, i + 2, i + 3, i + 4] for i in range(5)])
    dataset = TensorDataset(rows[:, :-1], rows[:, 1:])
    return Trainer(
        model, build_cyclic_dataloader(dataset, batch_size=2),
        build_dataloader(dataset, batch_size=2),
        build_optimizers(model, config), config,
        dataset_sha256="synthetic-dataset-v1",
    )


def test_loss_and_scheduler():
    logits = torch.zeros(2, 4, 16)
    labels = torch.zeros(2, 4, dtype=torch.long)
    assert compute_loss(logits, labels).item() == pytest.approx(math.log(16))
    config = TrainingConfig(max_steps=8, warmup_steps=2, tokenizer_path=None)
    multipliers = [get_lr_multiplier(i, config) for i in range(8)]
    assert multipliers[:2] == [0.5, 1.0]
    assert multipliers[2:] == sorted(multipliers[2:], reverse=True)
    assert multipliers[-1] == pytest.approx(config.min_lr_ratio)


def test_parameter_update_and_evaluation():
    trainer = make_trainer()
    before = {name: p.detach().clone() for name, p in trainer.model.named_parameters()}
    # 每个可训练参数必须恰好属于一个优化器。
    params = [p for opt in trainer.optimizers.values() for group in opt.param_groups
              for p in group["params"]]
    assert len(params) == len({id(p) for p in params})
    assert {id(p) for p in params} == {id(p) for p in trainer.model.parameters()}
    metrics = trainer.train_step()
    assert trainer.global_step == 1
    assert all(math.isfinite(value) for value in metrics.values())
    assert metrics["grad_norm"] > 0
    assert any(not torch.equal(before[name], p) for name, p in trainer.model.named_parameters())
    result = evaluate(trainer.model, trainer.val_loader, "cpu")
    assert math.isfinite(result["val_loss"])
    assert result["perplexity"] == pytest.approx(math.exp(result["val_loss"]))
    assert trainer.model.training  # evaluate 应恢复原先的训练模式


def test_tiny_dataset_overfit():
    trainer = make_trainer(max_steps=40)
    before = evaluate(trainer.model, trainer.val_loader, "cpu")["val_loss"]
    for _ in range(trainer.config.max_steps):
        trainer.train_step()
    after = evaluate(trainer.model, trainer.val_loader, "cpu")["val_loss"]
    # 这是同一小批数据的记忆能力测试，不是泛化能力评估。
    assert after < before * 0.5


def test_checkpoint_resume(tmp_path):
    trainer = make_trainer()
    for _ in range(2):
        trainer.train_step()
    path = tmp_path / "checkpoint_step_2.pt"
    trainer.save_checkpoint(path)
    weights_at_step_2 = {k: v.clone() for k, v in trainer.model.state_dict().items()}
    expected_rng = (random.random(), np.random.rand(), torch.rand(3))
    expected_metrics = [trainer.train_step() for _ in range(2)]

    # 新 Trainer + 新模型 + 新优化器，模拟重新启动训练程序。
    resumed = make_trainer()
    resumed.load_checkpoint(path)
    assert resumed.global_step == 2
    assert resumed.train_loader.batch_sampler.start_position == 8
    for k, v in resumed.model.state_dict().items():
        assert torch.equal(v, weights_at_step_2[k]), k
    assert random.random() == expected_rng[0]
    assert np.random.rand() == expected_rng[1]
    assert torch.equal(torch.rand(3), expected_rng[2])
    actual_metrics = [resumed.train_step() for _ in range(2)]
    assert resumed.global_step == trainer.global_step == 4
    assert actual_metrics == expected_metrics
    for k, v in resumed.model.state_dict().items():
        assert torch.equal(v, trainer.model.state_dict()[k]), k
