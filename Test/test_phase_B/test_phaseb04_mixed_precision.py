"""BF16 AMP、可选性能路径及单设备恢复；不假设 CUDA 可用。"""
import math
from pathlib import Path
import os
import subprocess
import sys

import pytest
import torch
from torch.utils.data import TensorDataset

from Experiment_Settings.config_loader.config_loader import load_experiment, build_training_config
from Step02_data.data06_data_loader import build_cyclic_dataloader, build_dataloader
from Step03_model.model00_configure.model00_config import BaseModelConfig
from Step03_model.model03_GPT_model.gpt_model import GPT
from Step03_model.model01_components.component06_kv_cache import KVCache
from Step04_training_pipeline.pipeline01_configure import TrainingConfig
from Step04_training_pipeline.pipeline02_loss import compute_loss
from Step04_training_pipeline.pipeline03_optimizer import build_optimizers
from Step04_training_pipeline.pipeline06_evaluator import evaluate
from Step04_training_pipeline.pipeline07_trainer import Trainer
from Step04_training_pipeline.pipeline08_pretrain import set_seed

ROOT = Path(__file__).resolve().parents[2]


def make_trainer(device="cpu", **options):
    set_seed(42)
    config = TrainingConfig(micro_batch_size=2, gradient_accumulation_steps=2,
                            max_steps=4, warmup_steps=1, tokenizer_path=None,
                            device=device, **options)
    model = GPT(BaseModelConfig(vocab_size=32, context_length=8, d_model=32,
                                n_layers=2, n_heads=4, n_kv_heads=2, d_ff=64,
                                use_residual_scaling=True, use_embedding_residual=True)).to(device)
    rows = torch.randint(32, (7, 9), generator=torch.Generator().manual_seed(7))
    data = TensorDataset(rows[:, :-1], rows[:, 1:])
    return Trainer(model, build_cyclic_dataloader(data, 2), build_dataloader(data, 2),
                   build_optimizers(model, config), config)


@pytest.mark.parametrize("precision,residual,gqa", [("fp32", False, False), ("bf16", False, False), ("bf16", True, True)])
def test_training_dtypes(precision, residual, gqa):
    trainer = make_trainer(precision=precision, bf16_residual=residual, native_gqa=gqa)
    model = trainer.raw_model
    assert model.bf16_residual is residual
    assert all(block.attention.native_gqa is gqa for block in model.blocks)
    dtypes = []
    residual_dtypes = []
    block_handle = model.blocks[0].register_forward_hook(lambda m, i, o: residual_dtypes.append(o.dtype))
    handle = model.blocks[0].attention.q_proj.register_forward_hook(lambda m, i, o: dtypes.append(o.dtype))
    before = [p.detach().clone() for p in model.parameters()]
    metrics = trainer.train_step()
    handle.remove()
    block_handle.remove()
    assert residual_dtypes == [torch.bfloat16 if residual else torch.float32] * 2
    expected = torch.bfloat16 if precision == "bf16" else torch.float32
    assert dtypes == [expected] * 2
    assert all(p.dtype == torch.float32 and p.grad.dtype == torch.float32 for p in model.parameters())
    assert model.lm_head.weight is model.embedding.embedding.weight
    assert any(not torch.equal(p, old) for p, old in zip(model.parameters(), before))
    assert all(math.isfinite(v) for v in metrics.values())
    for optimizer in trainer.optimizers.values():
        for state in optimizer.state.values():
            for value in state.values():
                if torch.is_tensor(value) and value.is_floating_point():
                    assert value.dtype == torch.float32
    ids, labels = trainer._get_batch()
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=precision == "bf16"):
        logits = model(ids)
        loss = compute_loss(logits, labels)
    assert logits.dtype == expected and loss.dtype == torch.float32
    assert math.isfinite(evaluate(model, trainer.val_loader, "cpu", amp_dtype=trainer.amp_dtype)["val_loss"])


def test_native_gqa_forward_and_gradients():
    reference = make_trainer(precision="fp32")
    native = make_trainer(precision="fp32", native_gqa=True)
    ids, labels = reference._get_batch()
    a, b = reference.model(ids), native.model(ids)
    torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)
    compute_loss(a, labels).backward()
    compute_loss(b, labels).backward()
    for p, q in zip(reference.model.parameters(), native.model.parameters()):
        torch.testing.assert_close(p.grad, q.grad, rtol=2e-4, atol=2e-6)


def test_bf16_resume_and_precision_guard(tmp_path):
    trainer = make_trainer(precision="bf16", native_gqa=True, bf16_residual=True)
    trainer.train_step()
    path = tmp_path / "checkpoint.pt"
    trainer.save_checkpoint(path)
    expected = trainer.train_step()
    resumed = make_trainer(precision="bf16", native_gqa=True, bf16_residual=True)
    resumed.load_checkpoint(path)
    assert resumed.train_step() == expected
    for a, b in zip(trainer.model.parameters(), resumed.model.parameters()):
        assert torch.equal(a, b)
    with pytest.raises(ValueError, match="precision"):
        make_trainer(precision="fp32").load_checkpoint(path)
    with pytest.raises(ValueError, match="native_gqa"):
        make_trainer(precision="bf16", bf16_residual=True).load_checkpoint(path)


def test_legacy_performance_defaults(tmp_path):
    trainer = make_trainer()
    path = tmp_path / "legacy.pt"
    trainer.save_checkpoint(path)
    saved = torch.load(path, weights_only=True)
    for name in ("compile_model", "native_gqa", "flash_attention", "bf16_residual", "fused_adamw",
                 "gradient_as_bucket_view", "gradient_communication", "pin_memory", "persistent_workers"):
        saved["training_config"].pop(name)
    torch.save(saved, path)
    make_trainer().load_checkpoint(path)
    with pytest.raises(ValueError, match="native_gqa"):
        make_trainer(native_gqa=True).load_checkpoint(path)


def test_candidate_yaml():
    for path in (ROOT / "Experiment_Settings/pretraining_configures").glob("exp*.yaml"):  # 仅三个正式候选；tiny Pilot 使用 FP32
        settings = load_experiment(path)
        if settings["training"]["max_steps"] is None:
            with pytest.raises(ValueError, match="max_steps"):
                build_training_config(settings)
            config = build_training_config(settings, max_steps=10, warmup_steps=1)
        else:
            config = build_training_config(settings)
        assert config.precision == "bf16" and isinstance(config.betas, tuple)


def test_ddp_bf16_bucket_view():
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    result = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone",
                             "--nproc-per-node=2", "-m", "Workflows.Phase_B_Base_Model_Scaling.workflow01_verify_ddp",
                             "--device", "cpu", "--precision", "bf16", "--bucket-view"],
                            cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "DDP verification passed." in result.stdout


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_flash_gqa_fused_adamw():
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("native CUDA BF16 required")
    trainer = make_trainer(device="cuda", precision="bf16", native_gqa=True,
                           flash_attention=True, bf16_residual=True, fused_adamw=True)
    assert math.isfinite(trainer.train_step()["train_loss"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_compile_preserves_parameter_identity():
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("native CUDA BF16 required")
    from torch.utils._triton import has_triton
    if not has_triton():
        pytest.skip("CUDA compile requires working Triton; cloud acceptance pending")
    trainer = make_trainer(device="cuda", precision="bf16", compile_model=True)
    raw = trainer.raw_model
    before = list(raw.state_dict())
    params = [id(p) for p in raw.parameters()]
    raw.compile()
    assert math.isfinite(trainer.train_step()["train_loss"])
    assert list(raw.state_dict()) == before
    assert [id(p) for p in raw.parameters()] == params
    assert raw.lm_head.weight is raw.embedding.embedding.weight


def test_bf16_cached_inference_compatibility():
    trainer = make_trainer(precision="bf16", native_gqa=True, bf16_residual=True)
    model = trainer.raw_model.eval()
    ids, _ = trainer._get_batch()
    caches = [KVCache(model.config.context_length) for _ in model.blocks]
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        expected = model(ids)
        prefill = model(ids[:, :4], kv_cache=caches)
        decode = model(ids[:, 4:], kv_cache=caches)
    torch.testing.assert_close(torch.cat([prefill, decode], dim=1), expected, rtol=0.03, atol=0.003)
    assert all(c.length == ids.shape[1] and c.key.dtype == torch.bfloat16 for c in caches)
