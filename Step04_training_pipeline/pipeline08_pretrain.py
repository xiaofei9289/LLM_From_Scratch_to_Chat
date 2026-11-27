
from contextlib import nullcontext

import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from Step02_data.data03_indexed_corpus import IndexedTokenCorpus
from Step02_data.data05_get_dataset import GPTDataset
from Step02_data.data06_data_loader import build_dataloader, build_cyclic_dataloader

from Step03_model.model00_configure.model00_config import BaseModelConfig
from Step03_model.model03_GPT_model.gpt_model import GPT

from .pipeline01_configure import TrainingConfig
from .pipeline05_checkpoint import dataset_fingerprint
from .pipeline03_optimizer import build_optimizers
from .pipeline07_trainer import Trainer
from .pipeline10_monitor import TrainingMonitor
from .pipeline09_parallelism.parallel01_configure import ParallelConfig
from .pipeline09_parallelism.parallel02_runtime import (
    initialize_parallel, cleanup_parallel, ParallelRuntime, get_device, deterministic_runtime_state,
)
from .pipeline09_parallelism.parallel03_data_parallel import require_ddp, wrap_data_parallel


def set_seed(seed: int):
    """设置随机种子。"""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_dataloaders(
    corpus_dir: Path,
    index_dir: Path,
    model_config: BaseModelConfig,
    train_config: TrainingConfig,
    num_workers: int = 0,
    use_validation: bool = True,
    rank: int = 0,
    world_size: int = 1,
    pin_memory: bool = False,
):
    """创建训练集和验证集 DataLoader。"""

    # 1. Training Corpus
    train_corpus = IndexedTokenCorpus(
        corpus_dir / "train"
    )

    # 2. Training Dataset
    train_dataset = GPTDataset(
        corpus=train_corpus,
        index_dir=index_dir,
        context_length=model_config.context_length,
        prefix="train",
    )

    # 3. Training DataLoader
    train_loader = build_cyclic_dataloader(
        dataset=train_dataset,
        batch_size=train_config.micro_batch_size,
        num_workers=num_workers,
        seed=train_config.seed,
        rank=rank,
        world_size=world_size,
        pin_memory=pin_memory,
        persistent_workers=train_config.persistent_workers,
    )

    # 4. Validation DataLoader
    val_loader = None

    if use_validation:
        val_corpus = IndexedTokenCorpus(
            corpus_dir / "val"
        )

        if val_corpus.num_tokens <= model_config.context_length:
            print("验证集 Token 不足，跳过验证。")

        else:
            val_dataset = GPTDataset(
                corpus=val_corpus,
                index_dir=index_dir,
                context_length=model_config.context_length,
                prefix="val",
            )

            val_loader = build_dataloader(
                dataset=val_dataset,
                batch_size=train_config.eval_batch_size or train_config.micro_batch_size,
                num_workers=num_workers,
                drop_last=False,
                pin_memory=pin_memory,
                persistent_workers=train_config.persistent_workers,
            )

    return train_loader, val_loader


def run_pretraining(
    model_config: BaseModelConfig,
    train_config: TrainingConfig,
    corpus_dir: str | Path,
    resume_path: str | Path | None = None,
    num_workers: int = 0,
    use_validation: bool = True,
    parallel_config: ParallelConfig | None = None,
    save_checkpoints: bool = True,
    on_ready=None,
    stop_after_step: int | None = None,
):
    """统一单设备与 DDP 入口，支持保存与严格续训。"""
    parallel_config = parallel_config or ParallelConfig(
        world_size=int(os.environ.get("WORLD_SIZE", "1"))
    )
    require_ddp(parallel_config)

    runtime = initialize_parallel(parallel_config, train_config.device,
                                  deterministic=train_config.deterministic)
    try:
        _run_pretraining(
            model_config, train_config, corpus_dir, resume_path,
            num_workers, use_validation, runtime, save_checkpoints, on_ready, stop_after_step,
        )
    finally:
        cleanup_parallel()


def _run_pretraining(
    model_config: BaseModelConfig,
    train_config: TrainingConfig,
    corpus_dir: str | Path,
    resume_path: str | Path | None,
    num_workers: int,
    use_validation: bool,
    runtime: ParallelRuntime,
    save_checkpoints: bool,
    on_ready=None,
    stop_after_step: int | None = None,
):
    # 固定本次训练使用的 Dataset 版本，Worker 也会使用这个绝对路径。
    corpus_dir = Path(corpus_dir).resolve()
    if not (corpus_dir / "_SUCCESS").is_file():
        raise ValueError(f"Dataset 尚未准备完成：{corpus_dir}，请先运行 Stage 2。")
    index_dir = corpus_dir / "indices"

    # 检查训练数据是否由当前 Tokenizer 编码，防止 Token ID 含义发生变化。
    # tokenizer_path=None 专用于不依赖真实 Tokenizer 的合成测试。
    current_hash = None
    if train_config.tokenizer_path is not None:
        # 一次读取，同时获得词表大小与指纹，无需初始化编码器。
        raw_bytes = Path(train_config.tokenizer_path).read_bytes()
        vocab_size = len(json.loads(raw_bytes)["vocab"])
        current_hash = hashlib.sha256(raw_bytes).hexdigest()
        if model_config.vocab_size != vocab_size:
            raise ValueError(
                f"模型 vocab_size={model_config.vocab_size} 与 "
                f"Tokenizer vocab_size={vocab_size} 不一致。"
            )

        splits = ("train", "val") if use_validation else ("train",)
        for split in splits:
            with open(corpus_dir / f"{split}.meta.json", encoding="utf-8") as file:
                saved_hash = json.load(file).get("tokenizer_sha256")
            if saved_hash != current_hash:
                raise ValueError(
                    f"{split} 数据与当前 Tokenizer 不一致，或缺少 Tokenizer 指纹。"
                    "请重新运行 Stage 2 准备数据。"
                )

    # ==========================================
    # 1. Runtime Setup
    # ==========================================

    set_seed(train_config.seed)

    device = runtime.device

    # ==========================================
    # 2. Build DataLoaders
    # ==========================================

    train_loader, val_loader = build_dataloaders(
        corpus_dir=corpus_dir,
        index_dir=index_dir,
        model_config=model_config,
        train_config=train_config,
        num_workers=num_workers,
        use_validation=use_validation and runtime.is_main,
        rank=runtime.dp_rank,
        world_size=runtime.config.dp_size,
        pin_memory=train_config.pin_memory and device.type == "cuda",
    )

    # 仅计算一次数据指纹，Checkpoint 保存时直接复用。
    # 验证集确实参与评估时，才将其文件纳入指纹。
    # 单节点 DDP 使用共享的不可变 Dataset；仅 Rank 0 扫描，包含实际验证集。
    data_hash = None
    if save_checkpoints or resume_path is not None:
        result = [None, None]
        if runtime.is_main:
            try:
                result[0] = dataset_fingerprint(
                    corpus_dir, include_validation=val_loader is not None,
                )
            except Exception as exc:
                if runtime.config.dp_size == 1:
                    raise
                result[1] = f"{type(exc).__name__}: {exc}"
        if runtime.config.dp_size > 1:
            dist.broadcast_object_list(result, src=0)
        if result[1] is not None:
            raise RuntimeError(f"Dataset fingerprint failed: {result[1]}")
        data_hash = result[0]

    # ==========================================
    # 3. Build GPT Model
    # ==========================================

    raw_model = GPT(model_config).to(device)
    if train_config.compile_model:
        # 原地编译，保留原始参数对象及 state_dict 命名。
        raw_model.compile()
    model = wrap_data_parallel(
        raw_model, runtime,
        gradient_as_bucket_view=train_config.gradient_as_bucket_view,
        gradient_communication=train_config.gradient_communication,
    )

    # ==========================================
    # 4. Build Optimizers
    # ==========================================

    optimizers = build_optimizers(
        raw_model,
        train_config,
    )

    # ==========================================
    # 5. Build Trainer
    # ==========================================

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizers=optimizers,
        config=train_config,
        dataset_sha256=data_hash,
        tokenizer_sha256=current_hash,
    )

    # ==========================================
    # 6. Resume Training
    # ==========================================

    if resume_path is not None:
        trainer.load_checkpoint(resume_path)

    if stop_after_step is not None and (not save_checkpoints or type(stop_after_step) is not int
                                       or not trainer.global_step < stop_after_step < train_config.max_steps):
        raise ValueError("Invalid stop_after_step for this training session.")

    # ==========================================
    # 7. Print Training Information
    # ==========================================

    num_parameters = sum(
        p.numel() for p in model.parameters()
    )

    tokens_per_step = (
        train_config.micro_batch_size
        * train_config.gradient_accumulation_steps
        * model_config.context_length
        * runtime.config.dp_size
    )

    if runtime.is_main:
        print(f"DP Size: {runtime.config.dp_size}")
        print(f"Device: {device}")
        print(f"Precision: {train_config.precision}; compile: {train_config.compile_model}; deterministic: {train_config.deterministic}")
        print(f"Vocabulary Size: {model_config.vocab_size:,}")
        print(f"Model Parameters: {num_parameters:,}")
        print(f"Training Samples: {len(train_loader.dataset):,}")
        print(f"Tokens per Step: {tokens_per_step:,}")
        print(f"Max Steps: {train_config.max_steps:,}")
        print(f"Start Step: {trainer.global_step:,}")

    # 可选实验记录：复用已校验的身份和实际运行信息，只由 Rank 0 落盘。
    if on_ready is not None:
        result = [None]
        if runtime.is_main:
            try:
                on_ready({
                    "dataset_sha256": data_hash,
                    "tokenizer_sha256": current_hash,
                    "model_parameters": num_parameters,
                    "trainable_parameters": sum(p.numel() for p in raw_model.parameters() if p.requires_grad),
                    "training_samples": len(train_loader.dataset),
                    "train_documents": train_loader.dataset.corpus.num_documents,
                    "train_tokens": train_loader.dataset.corpus.num_tokens,
                    "usable_train_tokens": len(train_loader.dataset) * model_config.context_length,
                    "validation_enabled": val_loader is not None,
                    "dp_size": runtime.config.dp_size,
                    "tokens_per_step": tokens_per_step,
                    "max_steps": train_config.max_steps,
                    "start_step": trainer.global_step,
                    "device": str(device),
                    "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                    "torch_version": str(torch.__version__),
                    "cuda_version": torch.version.cuda,
                    "backend": str(dist.get_backend()) if dist.is_initialized() else None,
                    "runtime_policy": deterministic_runtime_state(),
                })
            except Exception as exc:
                if runtime.config.dp_size == 1:
                    raise
                result[0] = f"{type(exc).__name__}: {exc}"
        if runtime.config.dp_size > 1:
            dist.broadcast_object_list(result, src=0)
        if result[0] is not None:
            raise RuntimeError(f"Experiment setup failed: {result[0]}")

    # ==========================================
    # 8. Start Training
    # ==========================================

    # 合成 benchmark 禁用 checkpoint 时默认不落盘；正式训练记录本地 CSV。
    monitor = (
        TrainingMonitor(trainer, Path(train_config.checkpoint_dir) / "training_metrics.csv",
                        resume=resume_path is not None)
        if (save_checkpoints and train_config.log_csv) or train_config.wandb_project
        else nullcontext()
    )
    with monitor as active_monitor:
        trainer.train(save_checkpoints=save_checkpoints, monitor=active_monitor, stop_after_step=stop_after_step)

