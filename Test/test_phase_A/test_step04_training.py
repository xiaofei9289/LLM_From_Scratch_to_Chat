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


# 扩展测试：训练组件、梯度及 Checkpoint 回归验证
from dataclasses import asdict, replace
import hashlib
from Step04_training_pipeline.pipeline03_optimizer import get_parameter_groups
from Step04_training_pipeline.pipeline04_scheduler import update_learning_rates
from Step04_training_pipeline.pipeline05_checkpoint import (
    dataset_fingerprint, tokenizer_fingerprint, capture_rng_state, restore_rng_state, load_checkpoint,
)
from Step04_training_pipeline.pipeline08_pretrain import run_pretraining


@pytest.mark.parametrize('overrides,message', [
    ({'micro_batch_size': 0}, 'positive'),
    ({'gradient_accumulation_steps': 0}, 'positive'),
    ({'grad_clip': 0}, 'positive'),
    ({'max_steps': 4, 'warmup_steps': 4}, 'warmup_steps'),
    ({'min_lr_ratio': 1.1}, 'min_lr_ratio'),
    ({'precision': 'fp16'}, 'fp32 and bf16'),
])
def test_training_config_invalid(overrides, message):
    with pytest.raises(ValueError, match=message):
        TrainingConfig(**overrides)


def test_loss_reference_and_ignore_index():
    logits = torch.tensor([[[1., 2., 3.], [3., 2., 1.], [0., 1., 0.]]], requires_grad=True)
    labels = torch.tensor([[2, -100, 1]])
    expected = torch.stack([torch.logsumexp(logits[0, i], 0) - logits[0, i, j]
                            for i, j in [(0, 2), (2, 1)]]).mean()
    loss = compute_loss(logits, labels)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert torch.equal(logits.grad[0, 1], torch.zeros(3))
    assert torch.isfinite(logits.grad).all()


@pytest.mark.parametrize('warmup', [0, 2])
def test_scheduler_reference(warmup):
    config = TrainingConfig(max_steps=8, warmup_steps=warmup, min_lr_ratio=0.2)
    start = max(warmup, 1)
    for count in range(1, 9):
        if count <= warmup:
            expected = count / warmup
        elif count <= start:
            expected = 1.0
        else:
            expected = 0.2 + 0.8 * (1 + math.cos(math.pi * (count-start)/(8-start))) / 2
        assert get_lr_multiplier(count-1, config) == pytest.approx(expected)
    assert get_lr_multiplier(100, config) == pytest.approx(0.2)


def test_scheduler_updates_all_groups():
    trainer = make_trainer()
    config = replace(trainer.config, max_steps=8, warmup_steps=2,
                     learning_rate=0.02, muon_learning_rate=0.04)
    result = update_learning_rates(trainer.optimizers, 0, config)
    assert result == pytest.approx({'adamw': 0.01, 'muon': 0.02})
    for name, optimizer in trainer.optimizers.items():
        assert all(group['lr'] == pytest.approx(result[name]) for group in optimizer.param_groups)


@pytest.mark.parametrize('tie_weights', [True, False])
def test_optimizer_parameter_groups(tie_weights):
    model = GPT(BaseModelConfig(vocab_size=16, context_length=4, d_model=16,
                               n_layers=1, n_heads=2, n_kv_heads=1, d_ff=32,
                               tie_weights=tie_weights, use_residual_scaling=True))
    model.resid_lambdas.requires_grad_(False)
    muon, adamw = get_parameter_groups(model, 0.1)
    linear_ids = {id(m.weight) for m in model.blocks.modules() if isinstance(m, torch.nn.Linear)}
    assert {id(p) for p in muon} == linear_ids
    params = muon + [p for group in adamw for p in group['params']]
    assert len(params) == len({id(p) for p in params})
    assert {id(p) for p in params} == {id(p) for p in model.parameters() if p.requires_grad}
    for group in adamw:
        for p in group['params']:
            assert group['weight_decay'] == (0.1 if p.ndim >= 2 else 0.0)
    assert id(model.embedding.embedding.weight) not in linear_ids
    assert id(model.lm_head.weight) not in linear_ids


def test_gradient_accumulation_matches_large_batch():
    # 两个 micro batch 与一个等大的 batch 应产生近似相同的梯度。
    small = make_trainer()
    large = make_trainer()
    large.config = replace(large.config, micro_batch_size=4, gradient_accumulation_steps=1)
    large.train_loader = build_cyclic_dataloader(small.train_loader.dataset, batch_size=4)
    a, b = small.train_step(), large.train_step()
    assert small.global_step == large.global_step == 1
    assert a['train_loss'] == pytest.approx(b['train_loss'], abs=1e-6)
    assert a['grad_norm'] == pytest.approx(b['grad_norm'], rel=1e-5)
    for p, q in zip(small.model.parameters(), large.model.parameters()):
        torch.testing.assert_close(p.grad, q.grad, atol=2e-7, rtol=1e-4)


def test_gradient_clipping_and_zero_grad():
    trainer, clean = make_trainer(), make_trainer()
    trainer.config = replace(trainer.config, grad_clip=0.01)
    clean.config = replace(clean.config, grad_clip=0.01)
    # 注入旧梯度，训练必须清除它们。
    for p in trainer.model.parameters():
        p.grad = torch.full_like(p, 100.)
    metrics, expected = trainer.train_step(), clean.train_step()
    assert metrics == expected
    assert metrics['grad_norm'] > 0.01
    norm = torch.stack([p.grad.norm() for p in trainer.model.parameters()]).norm()
    assert norm.item() <= 0.010001
    for p, q in zip(trainer.model.parameters(), clean.model.parameters()):
        assert torch.equal(p, q)


def test_evaluator_weighted_loss_and_batch_limit():
    trainer = make_trainer()
    x, y = trainer.val_loader.dataset.tensors
    y = y.clone()
    y[0, :3] = -100
    y[4, :] = -100
    loader = build_dataloader(TensorDataset(x, y), batch_size=2)
    trainer.model.eval()
    with torch.no_grad():
        expected = compute_loss(trainer.model(x), y).item()
        first = compute_loss(trainer.model(x[:2]), y[:2]).item()
    result = evaluate(trainer.model, loader, 'cpu')
    assert result['val_loss'] == pytest.approx(expected, abs=1e-6)
    assert result['perplexity'] == pytest.approx(math.exp(expected), rel=1e-6)
    assert not trainer.model.training
    assert evaluate(trainer.model, loader, 'cpu', max_batches=1)['val_loss'] == pytest.approx(first)
    assert all(p.grad is None for p in trainer.model.parameters())


def test_evaluator_empty_valid_tokens():
    trainer = make_trainer()
    x, y = trainer.val_loader.dataset.tensors
    loader = build_dataloader(TensorDataset(x, torch.full_like(y, -100)), batch_size=2)
    with pytest.raises(ValueError, match='No valid tokens'):
        evaluate(trainer.model, loader, 'cpu')
    assert trainer.model.training


def test_rng_state_roundtrip():
    set_seed(17)
    state = capture_rng_state()
    expected = random.random(), np.random.rand(), torch.rand(4)
    set_seed(99)
    restore_rng_state(state)
    assert random.random() == expected[0]
    assert np.random.rand() == expected[1]
    assert torch.equal(torch.rand(4), expected[2])


def test_checkpoint_contents_and_optimizer_state(tmp_path):
    trainer = make_trainer()
    trainer.train_step()
    path = tmp_path / 'nested' / 'checkpoint.pt'
    trainer.save_checkpoint(path)
    saved = torch.load(path, map_location='cpu', weights_only=True)
    assert saved['global_step'] == 1
    assert saved['model_config'] == asdict(trainer.model.config)
    assert saved['training_config'] == asdict(trainer.config)
    assert saved['dataset_sha256'] == trainer.dataset_sha256
    assert saved['data_schedule'] == 'infinite_cyclic_v1'
    assert set(saved['rng_state']) == {'python', 'numpy', 'torch', 'cuda'}
    assert not path.with_suffix('.pt.tmp').exists()
    restored = make_trainer()
    restored.load_checkpoint(path)
    for name, optimizer in restored.optimizers.items():
        actual, expected = optimizer.state_dict(), saved['optimizers'][name]
        assert actual['param_groups'] == expected['param_groups']
        assert actual['state'].keys() == expected['state'].keys()
        assert actual['state']
        for pid, state in actual['state'].items():
            for key, value in state.items():
                reference = expected['state'][pid][key]
                if torch.is_tensor(value):
                    assert torch.equal(value, reference)
                else:
                    assert value == reference


@pytest.mark.parametrize('change,message', [
    ('dataset', '训练数据'), ('tokenizer', 'Tokenizer'), ('schedule', '调度策略'),
    ('model', '模型配置'), ('max_steps', 'max_steps'), ('learning_rate', 'learning_rate'),
    ('gradient_accumulation_steps', 'gradient_accumulation_steps'),
])
def test_checkpoint_rejects_mismatch(tmp_path, change, message):
    trainer = make_trainer()
    trainer.tokenizer_sha256 = 'tokenizer-A'
    trainer.train_step()
    path = tmp_path / 'checkpoint.pt'
    trainer.save_checkpoint(path)
    target = make_trainer()
    kwargs = dict(path=path, model=target.model, optimizers=target.optimizers,
                  train_config=target.config, dataset_sha256=trainer.dataset_sha256,
                  tokenizer_sha256='tokenizer-A', data_schedule=trainer.data_schedule)
    if change == 'dataset':
        kwargs['dataset_sha256'] = 'different-dataset'
    elif change == 'tokenizer':
        kwargs['tokenizer_sha256'] = 'tokenizer-B'
    elif change == 'schedule':
        kwargs['data_schedule'] = 'fixed_epoch_v1'
    elif change == 'model':
        target.model.config = replace(target.model.config, rope_theta=20000.)
    else:
        kwargs['train_config'] = replace(target.config, **{change: getattr(target.config, change) * 2})
    before = {k: v.clone() for k, v in target.model.state_dict().items()}
    with pytest.raises(ValueError, match=message):
        load_checkpoint(**kwargs)
    assert all(torch.equal(v, before[k]) for k, v in target.model.state_dict().items())


def test_dataset_fingerprint_includes_indices_and_validation(tmp_path):
    # 仅构造指纹所需的文件，不作为真实训练数据使用。
    (tmp_path / 'indices').mkdir()
    for split in ('train', 'val'):
        for suffix in ('.bin', '.offsets.bin', '.meta.json'):
            (tmp_path / (split + suffix)).write_bytes(b'data')
        for suffix in ('document_idx.npy', 'sample_idx.npy', 'shuffle_idx.npy', 'index_meta.json'):
            (tmp_path / 'indices' / f'{split}_{suffix}').write_bytes(b'index')
    train_hash = dataset_fingerprint(tmp_path)
    full_hash = dataset_fingerprint(tmp_path, include_validation=True)
    (tmp_path / 'val.bin').write_bytes(b'different')
    assert dataset_fingerprint(tmp_path) == train_hash
    assert dataset_fingerprint(tmp_path, include_validation=True) != full_hash
    (tmp_path / 'indices/train_shuffle_idx.npy').write_bytes(b'other')
    assert dataset_fingerprint(tmp_path) != train_hash


def test_tokenizer_fingerprint(tmp_path):
    path = tmp_path / 'tokenizer.json'
    path.write_bytes(b'{"vocab": []}')
    assert tokenizer_fingerprint(path) == hashlib.sha256(path.read_bytes()).hexdigest()
    old = tokenizer_fingerprint(path)
    path.write_bytes(b'{"vocab": [1]}')
    assert tokenizer_fingerprint(path) != old
    assert tokenizer_fingerprint(None) is None


def test_pretraining_rejects_unpublished_dataset(tmp_path):
    trainer = make_trainer()
    with pytest.raises(ValueError, match='Dataset 尚未准备完成'):
        run_pretraining(trainer.model.config, trainer.config, tmp_path)


def test_training_loop_checkpoint_intervals(tmp_path):
    trainer = make_trainer()
    trainer.config = replace(trainer.config, checkpoint_dir=str(tmp_path),
                             checkpoint_interval=3, eval_interval=3, log_interval=3)
    trainer.train()
    assert trainer.global_step == 4
    assert {p.name for p in tmp_path.iterdir()} == {'checkpoint_step_3.pt', 'checkpoint_step_4.pt'}
    for step in (3, 4):
        saved = torch.load(tmp_path / f'checkpoint_step_{step}.pt', weights_only=True)
        assert saved['global_step'] == step


@pytest.mark.parametrize("name,value", [
    ("grad_clip", float("nan")), ("grad_clip", float("inf")), ("grad_clip", True),
    ("learning_rate", float("nan")), ("learning_rate", -1), ("muon_learning_rate", float("inf")),
    ("muon_momentum", 1), ("weight_decay", -1), ("betas", (0.9, 1)),
    ("betas", (True, 0.95)), ("betas", (0.9,)), ("min_lr_ratio", float("nan")),
    ("seed", -1), ("seed", 2**32), ("compile_model", 1), ("log_csv", "false"),
])
def test_stage04_numeric_and_flag_validation(name, value):
    with pytest.raises(ValueError, match=name):
        TrainingConfig(**{name: value})


@pytest.mark.parametrize("step", [-1, True, 1.5])
def test_stage04_invalid_scheduler_step(step):
    with pytest.raises(ValueError, match="step"):
        get_lr_multiplier(step, TrainingConfig())


@pytest.mark.parametrize("corruption", ["negative_step", "bool_step", "past_end", "optimizer_names", "optimizer_groups", "model_shape", "rng"])
def test_stage04_checkpoint_preflight_does_not_mutate(tmp_path, corruption):
    source = make_trainer()
    source.train_step()
    path = tmp_path / "checkpoint.pt"
    source.save_checkpoint(path)
    saved = torch.load(path, weights_only=True)
    if corruption == "negative_step":
        saved["global_step"] = -1
    elif corruption == "bool_step":
        saved["global_step"] = True
    elif corruption == "past_end":
        saved["global_step"] = source.config.max_steps + 1
    elif corruption == "optimizer_names":
        saved["optimizers"].pop("muon")
    elif corruption == "optimizer_groups":
        saved["optimizers"]["muon"]["param_groups"] = []
    elif corruption == "model_shape":
        key = next(iter(saved["model"]))
        saved["model"][key] = torch.zeros(1)
    else:
        saved["rng_state"].pop("numpy")
    torch.save(saved, path)
    target = make_trainer()
    before = {name: value.clone() for name, value in target.raw_model.state_dict().items()}
    rng = torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        target.load_checkpoint(path)
    assert target.global_step == 0
    assert target.train_loader.batch_sampler.start_position == 0
    assert all(torch.equal(before[name], value) for name, value in target.raw_model.state_dict().items())
    assert all(not optimizer.state for optimizer in target.optimizers.values())
    assert torch.equal(torch.get_rng_state(), rng)


@pytest.mark.parametrize("kwargs", [{"num_workers": True}, {"num_workers": -1}, {"use_validation": 1}, {"save_checkpoints": 0}])
def test_stage04_entry_validation(tmp_path, kwargs):
    trainer = make_trainer()
    with pytest.raises(ValueError):
        run_pretraining(trainer.raw_model.config, trainer.config, tmp_path, **kwargs)


def test_shared_rng_context_restores_after_failure():
    from Step04_training_pipeline.pipeline05_checkpoint import capture_rng_state, preserve_rng_state
    before = capture_rng_state(torch.device('cpu'))
    with pytest.raises(RuntimeError, match='injected'):
        with preserve_rng_state(torch.device('cpu')):
            random.random(); np.random.rand(); torch.rand(4)
            raise RuntimeError('injected')
    after = capture_rng_state(torch.device('cpu'))
    assert before['python'] == after['python'] and before['numpy'] == after['numpy']
    assert torch.equal(before['torch'], after['torch'])


def test_shared_checkpoint_scan_and_output(tmp_path):
    from Step04_training_pipeline.pipeline05_checkpoint import list_checkpoints, validate_training_output, prune_checkpoints
    output = tmp_path / 'output'
    output.mkdir()
    external = tmp_path / 'external.pt'
    external.write_bytes(b'keep')
    validate_training_output(output, external)
    with pytest.raises(ValueError, match='latest checkpoint'):
        validate_training_output(output, external, require_local_resume=True)
    p2, p10 = [output / f'checkpoint_step_{n}.pt' for n in (2, 10)]
    p10.touch(); p2.touch()
    assert list_checkpoints(output) == [p2, p10]
    with pytest.raises(FileExistsError):
        validate_training_output(output)
    with pytest.raises(ValueError, match='latest checkpoint'):
        validate_training_output(output, p2)
    validate_training_output(output, p10, require_local_resume=True)
    link = output / 'checkpoint_step_3.pt'
    link.symlink_to(external)
    with pytest.raises(ValueError, match='ambiguous'):
        validate_training_output(output, p10)
    prune_checkpoints(output, 1)
    assert not p2.exists() and p10.exists() and link.is_symlink() and external.read_bytes() == b'keep'
    link.unlink()
    p10.unlink()
    (output / 'training_metrics.csv').touch()
    with pytest.raises(ValueError, match='unrelated metrics'):
        validate_training_output(output, external)
