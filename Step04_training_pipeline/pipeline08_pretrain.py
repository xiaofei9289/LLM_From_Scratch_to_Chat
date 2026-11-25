
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from Step02_data.data03_indexed_corpus import IndexedTokenCorpus
from Step02_data.data05_get_dataset import GPTDataset
from Step02_data.data06_data_loader import build_dataloader, build_cyclic_dataloader

from Step03_model.model00_configure.model00_config import BaseModelConfig
from Step03_model.model03_GPT_model.gpt_model import GPT

from .pipeline01_configure import TrainingConfig
from .pipeline05_checkpoint import dataset_fingerprint
from .pipeline03_optimizer import build_optimizers
from .pipeline07_trainer import Trainer


def set_seed(seed: int):
    """设置随机种子。"""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(device: str) -> torch.device:
    """选择训练设备。"""

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    return torch.device(device)


def build_dataloaders(
    corpus_dir: Path,
    index_dir: Path,
    model_config: BaseModelConfig,
    train_config: TrainingConfig,
    num_workers: int = 0,
    use_validation: bool = True,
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
                batch_size=train_config.micro_batch_size,
                num_workers=num_workers,
                drop_last=False,
            )

    return train_loader, val_loader


def run_pretraining(
    model_config: BaseModelConfig,
    train_config: TrainingConfig,
    corpus_dir: str | Path,
    resume_path: str | Path | None = None,
    num_workers: int = 0,
    use_validation: bool = True,
):
    """接收 Workflow 的模型和训练配置，执行 GPT 预训练。"""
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

    device = get_device(train_config.device)

    # ==========================================
    # 2. Build DataLoaders
    # ==========================================

    train_loader, val_loader = build_dataloaders(
        corpus_dir=corpus_dir,
        index_dir=index_dir,
        model_config=model_config,
        train_config=train_config,
        num_workers=num_workers,
        use_validation=use_validation,
    )

    # 仅计算一次数据指纹，Checkpoint 保存时直接复用。
    # 验证集确实参与评估时，才将其文件纳入指纹。
    data_hash = dataset_fingerprint(
        corpus_dir,
        include_validation=val_loader is not None,
    )

    # ==========================================
    # 3. Build GPT Model
    # ==========================================

    model = GPT(model_config)
    model = model.to(device)

    # ==========================================
    # 4. Build Optimizers
    # ==========================================

    optimizers = build_optimizers(
        model,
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
    )

    print(f"Device: {device}")
    print(f"Vocabulary Size: {model_config.vocab_size:,}")
    print(f"Model Parameters: {num_parameters:,}")
    print(f"Training Samples: {len(train_loader.dataset):,}")
    print(f"Tokens per Step: {tokens_per_step:,}")
    print(f"Max Steps: {train_config.max_steps:,}")
    print(f"Start Step: {trainer.global_step:,}")

    # ==========================================
    # 8. Start Training
    # ==========================================

    trainer.train()

