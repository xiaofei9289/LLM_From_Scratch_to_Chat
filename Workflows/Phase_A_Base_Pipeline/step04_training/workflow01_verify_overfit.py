"""Step04.4: 小规模过拟合验证（不使用真实语料或保存 Checkpoint）。"""
import argparse
import math
import time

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


def verify(device):
    set_seed(42)
    config = TrainingConfig(
        micro_batch_size=2, gradient_accumulation_steps=2,
        max_steps=40, warmup_steps=1, device=device, tokenizer_path=None,
        learning_rate=0.01, muon_learning_rate=0.01,
    )
    model = GPT(BaseModelConfig(
        vocab_size=16, context_length=4, d_model=16, n_layers=1,
        n_heads=2, n_kv_heads=1, d_ff=32,
    )).to(device)

    # 5 个固定样本，每个样本包含 4 个 next-token 预测目标。
    # 训练与评估故意使用同一份数据，检验记忆能力，而非泛化能力。
    rows = torch.tensor([[i, i + 1, i + 2, i + 3, i + 4] for i in range(5)])
    dataset = TensorDataset(rows[:, :-1], rows[:, 1:])
    trainer = Trainer(
        model, build_cyclic_dataloader(dataset, batch_size=2),
        build_dataloader(dataset, batch_size=2),
        build_optimizers(model, config), config,
    )
    initial = {name: p.detach().clone() for name, p in model.named_parameters()}
    before = evaluate(model, trainer.val_loader, device)
    print(f"\n--- {device.upper()} / FP32 ---")
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Step  0 | Same-data loss: {before['val_loss']:.6f} | PPL: {before['perplexity']:.6f}")
    finite = math.isfinite(before['val_loss'])
    for _ in range(config.max_steps):
        metrics = trainer.train_step()
        finite = finite and all(math.isfinite(v) for v in metrics.values())
        step = trainer.global_step
        if step == 1 or step % 5 == 0:
            result = evaluate(model, trainer.val_loader, device)
            finite = finite and all(math.isfinite(v) for v in result.values())
            print(f"Step {step:2d} | Train loss: {metrics['train_loss']:.6f} | "
                  f"Same-data loss: {result['val_loss']:.6f} | PPL: {result['perplexity']:.6f} | "
                  f"Grad norm: {metrics['grad_norm']:.6f} | "
                  f"AdamW LR: {metrics['adamw_lr']:.2e} | Muon LR: {metrics['muon_lr']:.2e}")
    after = evaluate(model, trainer.val_loader, device)
    with torch.no_grad():
        model.eval()
        predictions = model(rows[:, :-1].to(device)).argmax(dim=-1).cpu()
    accuracy = (predictions == rows[:, 1:]).float().mean().item()
    print(f"Initial loss: {before['val_loss']:.6f}")
    print(f"Final loss:   {after['val_loss']:.6f}")
    print(f"Loss reduction: {100 * (1 - after['val_loss'] / before['val_loss']):.2f}%")
    print(f"Same-data next-token accuracy: {accuracy:.2%} (diagnostic only)")
    print(f"Example X:          {rows[0, :-1].tolist()}")
    print(f"Expected Y:         {rows[0, 1:].tolist()}")
    print(f"Predicted Y:        {predictions[0].tolist()}")
    checks = [
        ("Training and evaluation metrics are finite", finite and all(math.isfinite(v) for v in after.values())),
        ("All 40 optimizer steps completed", trainer.global_step == config.max_steps),
        ("Model parameters updated", any(not torch.equal(initial[n], p) for n, p in model.named_parameters())),
        ("Same-data loss decreased by more than 50%", after['val_loss'] < before['val_loss'] * 0.5),
    ]
    for name, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    return [ok for _, ok in checks]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'cuda', 'both'], default='both')
    args = parser.parse_args()
    if args.device in ('both', 'cuda') and not torch.cuda.is_available():
        parser.error('CUDA unavailable. Use --device cpu for CPU-only verification.')
    devices = ['cpu', 'cuda'] if args.device == 'both' else [args.device]
    start = time.perf_counter()
    print('=== Step04 - Tiny Dataset Overfit Verification ===')
    print('Seed: 42 | Samples: 5 | Context length: 4 | Vocabulary size: 16')
    print('Micro batch: 2 | Accumulation: 2 | Steps: 40 | Optimizers: Muon + AdamW')
    print('Training and evaluation use the SAME synthetic dataset.')
    results = []
    for device in devices:
        results.extend(verify(device))
    print(f'\nChecks: {sum(results)}/{len(results)} passed')
    print(f'Elapsed: {time.perf_counter() - start:.2f}s')
    print(f"Overfit Verification: {'PASSED' if all(results) else 'FAILED'}")
    return 0 if all(results) else 1


if __name__ == '__main__':
    raise SystemExit(main())
