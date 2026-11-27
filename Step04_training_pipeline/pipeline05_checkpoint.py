"""保存和恢复 GPT 训练状态，兼容旧版 Checkpoint。"""

import hashlib
import random
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import Optimizer

from .pipeline01_configure import TrainingConfig


def tokenizer_fingerprint(path: str | Path | None) -> str | None:
    """独立查询磁盘文件指纹；训练与推理身份应使用已读取内容的指纹。"""
    if path is None:
        return None

    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def dataset_fingerprint(corpus_dir: str | Path, include_validation: bool = False) -> str:
    """计算语料、索引及索引配置的 SHA256，确认恢复训练使用相同的数据。"""
    corpus_dir = Path(corpus_dir)
    fingerprint = hashlib.sha256()

    splits = ("train", "val") if include_validation else ("train",)
    for split in splits:
        files = [
            f"{split}.bin",
            f"{split}.offsets.bin",
            f"{split}.meta.json",
            f"indices/{split}_document_idx.npy",
            f"indices/{split}_sample_idx.npy",
            f"indices/{split}_shuffle_idx.npy",
        ]

        # 新索引的配置也参与哈希；旧索引保持原来的指纹算法。
        index_meta = f"indices/{split}_index_meta.json"
        if (corpus_dir / index_meta).exists():
            files.append(index_meta)

        for name in files:
            path = corpus_dir / name
            # 文件名和长度也参与哈希，避免不同文件内容拼接后产生歧义。
            fingerprint.update(name.encode("utf-8"))
            fingerprint.update(path.stat().st_size.to_bytes(8, "big"))

            # 分块读取大语料，避免把整个 .bin 加载到内存。
            with open(path, "rb") as file:
                for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
                    fingerprint.update(chunk)

    return fingerprint.hexdigest()


def capture_rng_state(device: torch.device | None = None) -> dict:
    """保存随机状态，用于恢复后继续生成相同的随机数。"""
    numpy_state = np.random.get_state()

    return {
        "python": random.getstate(),
        # NumPy 的 ndarray 转成 list，确保可以用 weights_only=True 加载。
        "numpy": (
            numpy_state[0],
            numpy_state[1].tolist(),
            numpy_state[2],
            numpy_state[3],
            numpy_state[4],
        ),
        "torch": torch.get_rng_state(),
        "cuda": (
            torch.cuda.get_rng_state_all() if device is None and torch.cuda.is_available()
            else [torch.cuda.get_rng_state(device)] if device is not None and device.type == "cuda"
            else []
        ),
    }


def restore_rng_state(state: dict, device: torch.device | None = None) -> None:
    """恢复 Python、NumPy、PyTorch 和 CUDA 随机状态。"""
    # CPU 训练也可能保存 CUDA RNG（机器有 GPU 时）。
    # 先完成 CUDA 延迟初始化，避免之前排队的 manual_seed 覆盖恢复值。
    has_cuda_state = bool(state["cuda"]) and torch.cuda.is_available()
    if has_cuda_state:
        expected_count = torch.cuda.device_count() if device is None else int(device.type == "cuda")
        if len(state["cuda"]) != expected_count:
            raise ValueError("CUDA 设备数量与 Checkpoint 不一致。")
        torch.cuda.init()

    random.setstate(state["python"])

    name, keys, pos, has_gauss, cached_gaussian = state["numpy"]
    np.random.set_state((
        name, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached_gaussian
    ))

    torch.set_rng_state(state["torch"])

    if has_cuda_state:
        if device is None:
            torch.cuda.set_rng_state_all(state["cuda"])
        else:
            torch.cuda.set_rng_state(state["cuda"][0], device)


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizers: dict[str, Optimizer],
    global_step: int,
    train_config: TrainingConfig | None = None,
    dataset_sha256: str | None = None,
    tokenizer_sha256: str | None = None,
    data_schedule: str = "fixed_epoch_v1",
    parallel_topology: dict | None = None,
    rank_rng_states: list[dict] | None = None,
    task_identity: dict | None = None,
) -> None:
    """保存模型、优化器、训练进度、配置、数据身份和随机状态。"""
    if train_config is not None and train_config.tokenizer_path is not None and tokenizer_sha256 is None:
        raise ValueError("缺少训练开始时校验过的 Tokenizer 指纹。")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model": model.state_dict(),
        "optimizers": {
            name: optimizer.state_dict() for name, optimizer in optimizers.items()
        },
        "global_step": global_step,
        "data_schedule": data_schedule,
        "model_config": asdict(model.config),
        "training_config": asdict(train_config) if train_config is not None else None,
        "tokenizer_sha256": tokenizer_sha256,
        "dataset_sha256": dataset_sha256,
    }
    if task_identity is not None:
        checkpoint["task_identity"] = task_identity
    if parallel_topology is None:
        checkpoint["rng_state"] = capture_rng_state()
    else:
        checkpoint["parallel_topology"] = parallel_topology
        checkpoint["rank_rng_states"] = rank_rng_states

    # 先写入临时文件，完整保存后再替换目标文件。
    temp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, temp_path)
    temp_path.replace(path)


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizers: dict[str, Optimizer],
    train_config: TrainingConfig | None = None,
    dataset_sha256: str | None = None,
    tokenizer_sha256: str | None = None,
    data_schedule: str = "fixed_epoch_v1",
    parallel_topology: dict | None = None,
    dp_rank: int = 0,
    device: torch.device | None = None,
    task_identity: dict | None = None,
) -> int:
    """检查配置与数据身份后恢复训练状态，返回训练步数。"""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    # 新阶段身份与旧预训练互斥；旧 checkpoint 保持原行为。
    if checkpoint.get("task_identity") != task_identity:
        raise ValueError("训练阶段或任务身份与 Checkpoint 不一致。")
    if task_identity is not None:
        if train_config is None or checkpoint.get("training_config") != asdict(train_config):
            raise ValueError("SFT 严格续训要求完整训练配置一致。")
        if (checkpoint.get("dataset_sha256") != dataset_sha256 or not dataset_sha256
                or checkpoint.get("tokenizer_sha256") != tokenizer_sha256 or not tokenizer_sha256
                or checkpoint.get("model_config") != asdict(model.config)
                or set(checkpoint["optimizers"]) != set(optimizers)
                or type(checkpoint.get("global_step")) is not int
                or not 0 <= checkpoint["global_step"] <= train_config.max_steps):
            raise ValueError("SFT Checkpoint 缺少完整身份或训练状态。")

    # DDP 严格续训只支持相同 DP 拓扑；单卡旧格式仍可加载。
    if checkpoint.get("parallel_topology") != parallel_topology:
        raise ValueError("并行拓扑与 Checkpoint 不一致，拒绝严格续训。")
    if parallel_topology is not None:
        rank_states = checkpoint.get("rank_rng_states")
        if rank_states is None or len(rank_states) != parallel_topology["dp_size"]:
            raise ValueError("Checkpoint 缺少完整的各 Rank RNG 状态。")
        rng_state = rank_states[dp_rank]
    else:
        rng_state = checkpoint.get("rng_state")

    if task_identity is not None and rng_state is None:
        raise ValueError("SFT Checkpoint 缺少 RNG 状态。")

    # 旧 Checkpoint 使用固定 Epoch 调度，不允许与循环调度混用续训。
    if checkpoint.get("data_schedule", "fixed_epoch_v1") != data_schedule:
        raise ValueError("训练数据调度策略与 Checkpoint 不一致，拒绝恢复训练。")

    # 旧版没有 model_config；新版检查模型结构，避免静默加载错误配置。
    saved_config = checkpoint.get("model_config")
    if saved_config is not None and saved_config != asdict(model.config):
        raise ValueError("模型配置与 Checkpoint 不一致。")

    # 使用训练入口已经校验过的指纹；不重新读取磁盘上的词表。
    saved_hash = checkpoint.get("tokenizer_sha256")
    if saved_hash is not None and saved_hash != tokenizer_sha256:
        raise ValueError("Tokenizer 与 Checkpoint 不一致，或缺少当前 Tokenizer 指纹。")
    if saved_hash is None and tokenizer_sha256 is not None:
        print("提示：旧 Checkpoint 缺少 Tokenizer 指纹，无法验证词表一致性。")

    # 新版必须使用相同的数据；旧版缺少指纹时允许加载，但无法严格验证。
    saved_data_hash = checkpoint.get("dataset_sha256")
    if saved_data_hash is not None:
        if dataset_sha256 is None or saved_data_hash != dataset_sha256:
            raise ValueError("训练数据或索引与 Checkpoint 不一致，拒绝恢复训练。")
    elif dataset_sha256 is not None:
        print("提示：旧 Checkpoint 缺少 Dataset 指纹，无法验证训练数据一致性。")

    # 严格续训：这些配置决定 Batch、参数更新与学习率曲线。
    # 验证频率也要保持一致，因为验证时创建 DataLoader 可能消耗随机状态。
    strict_fields = (
        "micro_batch_size",
        "gradient_accumulation_steps",
        "max_steps",
        "grad_clip",
        "learning_rate",
        "muon_learning_rate",
        "muon_momentum",
        "weight_decay",
        "betas",
        "warmup_steps",
        "min_lr_ratio",
        "eval_interval",
        "eval_batches",
        "precision",
    )

    if train_config is not None:
        saved_training_config = checkpoint.get("training_config")
        # 旧 Checkpoint 未记录实际计算策略，不能作为确定性续训起点。
        if saved_training_config is None or "deterministic" not in saved_training_config:
            if train_config.deterministic:
                raise ValueError("旧 Checkpoint 缺少 deterministic 配置，拒绝确定性续训。")
            print("提示：旧 Checkpoint 缺少 deterministic 配置，无法验证历史计算策略。")
        elif (type(saved_training_config["deterministic"]) is not bool
              or saved_training_config["deterministic"] != train_config.deterministic):
            raise ValueError("训练配置 deterministic 与 Checkpoint 不一致。")

        if saved_training_config is not None:
            current_config = asdict(train_config)
            # 旧 checkpoint 的验证 batch 等于训练 micro batch。
            saved_eval_batch = saved_training_config.get("eval_batch_size") or saved_training_config.get("micro_batch_size")
            current_eval_batch = train_config.eval_batch_size or train_config.micro_batch_size
            if saved_eval_batch is not None and saved_eval_batch != current_eval_batch:
                raise ValueError("训练配置 eval_batch_size 与 Checkpoint 不一致。")
            # 老 Checkpoint 没有性能开关，其行为对应新配置的默认值。
            performance_fields = (
                "compile_model", "native_gqa", "flash_attention", "bf16_residual",
                "fused_adamw", "gradient_as_bucket_view", "gradient_communication",
                "pin_memory", "persistent_workers",
            )
            defaults = asdict(TrainingConfig())
            for name in strict_fields + performance_fields:
                if name not in saved_training_config and name not in performance_fields:
                    continue
                saved_value = saved_training_config.get(name, defaults[name])
                if saved_value != current_config[name]:
                    raise ValueError(
                        f"训练配置 {name} 与 Checkpoint 不一致："
                        f"保存值={saved_value!r}，当前值={current_config[name]!r}"
                    )

        # 旧 Checkpoint 仍可以加载，但缺少信息时无法保证严格续训。
        if (
            saved_training_config is None
            or rng_state is None
            or any(name not in saved_training_config for name in strict_fields)
        ):
            print("提示：Checkpoint 缺少完整训练配置或随机状态，无法保证严格断点续训。")

    model.load_state_dict(checkpoint["model"])
    for name, optimizer in optimizers.items():
        optimizer.load_state_dict(checkpoint["optimizers"][name])

    if rng_state is not None:
        restore_rng_state(rng_state, device if parallel_topology is not None else None)

    return checkpoint["global_step"]


def prune_checkpoints(directory: str | Path, keep_last: int | None) -> None:
    """仅清理标准步数命名的完整 checkpoint；调用者保证新保存已成功。"""
    if keep_last is None:
        return
    if type(keep_last) is not int or keep_last <= 0:
        raise ValueError("keep_last must be a positive integer or None.")
    checkpoints = []
    for path in Path(directory).glob("checkpoint_step_*.pt"):
        match = re.fullmatch(r"checkpoint_step_(\d+)\.pt", path.name)
        if match and path.is_file() and not path.is_symlink():
            checkpoints.append((int(match.group(1)), path))
    for _, path in sorted(checkpoints, key=lambda item: item[0])[:-keep_last]:
        path.unlink()


def read_parent_checkpoint(path: str | Path, tokenizer_sha256: str) -> tuple[dict, str]:
    """新训练任务只继承模型权重；用同一打开文件计算父身份并读取。"""
    with open(path, "rb") as file:
        fingerprint = hashlib.file_digest(file, "sha256").hexdigest()
        file.seek(0)
        checkpoint = torch.load(file, map_location="cpu", weights_only=True)
    if checkpoint.get("task_identity") is not None:
        raise ValueError("SFT 初始化要求 Base Model Checkpoint。")
    if not tokenizer_sha256 or checkpoint.get("tokenizer_sha256") != tokenizer_sha256:
        raise ValueError("Base Checkpoint Tokenizer 身份不一致或缺失。")
    if not checkpoint.get("model_config") or "model" not in checkpoint:
        raise ValueError("Base Checkpoint 缺少模型配置或权重。")
    return checkpoint, fingerprint
