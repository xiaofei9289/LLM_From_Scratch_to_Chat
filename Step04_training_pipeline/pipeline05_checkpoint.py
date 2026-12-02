"""保存和恢复 GPT 训练状态，兼容旧版 Checkpoint。"""

import hashlib
import random
import re
from contextlib import contextmanager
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


@contextmanager
def preserve_rng_state(device: torch.device | None = None):
    """Keep RNG unchanged even if a logging or positioning operation fails."""
    state = capture_rng_state(device)
    try:
        yield
    finally:
        restore_rng_state(state, device)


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

    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must contain a mapping.")
    # 新阶段身份与旧预训练互斥；旧 checkpoint 保持原行为。
    if checkpoint.get("task_identity") != task_identity:
        raise ValueError("训练阶段或任务身份与 Checkpoint 不一致。")
    step = checkpoint.get("global_step")
    if type(step) is not int or step < 0 or (train_config is not None and step > train_config.max_steps):
        raise ValueError("Invalid Checkpoint global_step.")
    saved_optimizers = checkpoint.get("optimizers")
    if not isinstance(saved_optimizers, dict) or set(saved_optimizers) != set(optimizers):
        raise ValueError("Checkpoint optimizer names mismatch.")
    if not isinstance(checkpoint.get("model"), dict):
        raise ValueError("Checkpoint model state must be a mapping.")
    if type(dp_rank) is not int or not 0 <= dp_rank < (parallel_topology["dp_size"] if parallel_topology else 1):
        raise ValueError("Invalid Checkpoint dp_rank.")

    if task_identity is not None:
        if train_config is None or checkpoint.get("training_config") != asdict(train_config):
            raise ValueError("SFT 严格续训要求完整训练配置一致。")

    # DDP 严格续训只支持相同 DP 拓扑；单卡旧格式仍可加载。
    if checkpoint.get("parallel_topology") != parallel_topology:
        raise ValueError("并行拓扑与 Checkpoint 不一致，拒绝严格续训。")
    if parallel_topology is not None:
        rank_states = checkpoint.get("rank_rng_states")
        if not isinstance(rank_states, list) or len(rank_states) != parallel_topology["dp_size"] or any(not isinstance(state, dict) for state in rank_states):
            raise ValueError("Checkpoint 缺少完整的各 Rank RNG 状态。")
        rng_state = rank_states[dp_rank]
    else:
        rng_state = checkpoint.get("rng_state")

    if rng_state is None and (task_identity is not None or (train_config is not None and train_config.deterministic)):
        raise ValueError("Strict Checkpoint 缺少 RNG 状态。")

    # 旧 Checkpoint 使用固定 Epoch 调度，不允许与循环调度混用续训。
    if checkpoint.get("data_schedule", "fixed_epoch_v1") != data_schedule:
        raise ValueError("训练数据调度策略与 Checkpoint 不一致，拒绝恢复训练。")

    # SFT requires all identities; legacy pretraining may omit them, with warnings.
    for key, current, label in (
        ("model_config", asdict(model.config), "模型配置"),
        ("tokenizer_sha256", tokenizer_sha256, "Tokenizer"),
        ("dataset_sha256", dataset_sha256, "训练数据或索引"),
    ):
        saved = checkpoint.get(key)
        if task_identity is not None and (not saved or not current or saved != current):
            raise ValueError("SFT Checkpoint 缺少完整身份或训练状态。")
        if saved is not None and saved != current:
            raise ValueError(f"{label} 与 Checkpoint 不一致，拒绝恢复训练。")
        if saved is None and current is not None and key != "model_config":
            print(f"提示：旧 Checkpoint 缺少 {label} 指纹，无法验证一致性。")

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

    # Validate structural mismatches before model/optimizer mutation. Not a transactional rollback
    # for arbitrary corrupted tensor payloads or failures inside torch.load_state_dict.
    current_model = model.state_dict()
    saved_model = checkpoint["model"]
    if set(saved_model) != set(current_model) or any(
            not isinstance(saved_model[name], torch.Tensor) or saved_model[name].shape != value.shape
            for name, value in current_model.items()):
        raise ValueError("Checkpoint model state keys or shapes mismatch.")
    for name, optimizer in optimizers.items():
        state = saved_optimizers[name]
        groups = state.get("param_groups") if isinstance(state, dict) else None
        if (not isinstance(groups, list) or not isinstance(state.get("state"), dict)
                or len(groups) != len(optimizer.param_groups)
                or any(not isinstance(group, dict) or not isinstance(group.get("params"), list)
                       or len(group["params"]) != len(current["params"])
                       for group, current in zip(groups, optimizer.param_groups))):
            raise ValueError(f"Checkpoint optimizer parameter groups mismatch: {name}")
    if rng_state is not None:
        if not isinstance(rng_state, dict) or set(rng_state) != {"python", "numpy", "torch", "cuda"}:
            raise ValueError("Invalid Checkpoint RNG state.")
        # Independent CPU generators validate payload without advancing training RNG.
        random.Random().setstate(rng_state["python"])
        name, keys, pos, has_gauss, cached = rng_state["numpy"]
        np.random.RandomState().set_state((name, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached))
        torch.Generator(device="cpu").set_state(rng_state["torch"])
        if rng_state["cuda"] and torch.cuda.is_available():
            expected = torch.cuda.device_count() if parallel_topology is None or device is None else int(device.type == "cuda")
            if len(rng_state["cuda"]) != expected:
                raise ValueError("CUDA 设备数量与 Checkpoint 不一致。")
    model.load_state_dict(checkpoint["model"])
    for name, optimizer in optimizers.items():
        optimizer.load_state_dict(checkpoint["optimizers"][name])

    if rng_state is not None:
        restore_rng_state(rng_state, device if parallel_topology is not None else None)

    return step


def list_checkpoints(directory: str | Path) -> list[Path]:
    """Standard complete-file names only; never follow symlinks for retention."""
    paths = [p for p in Path(directory).glob("checkpoint_step_*.pt")
             if re.fullmatch(r"checkpoint_step_(0|[1-9][0-9]*)\.pt", p.name)
             and p.is_file() and not p.is_symlink()]
    return sorted(paths, key=lambda p: int(p.stem.rsplit("_", 1)[-1]))


def validate_training_output(directory, resume_path=None, *, require_local_resume=False):
    """New run: empty of training artifacts. Resume: latest local checkpoint.

    Direct pretraining may branch into an empty output directory; SFT and
    experiment runs require the latest checkpoint of their original directory.
    """
    directory = Path(directory)
    existing = list_checkpoints(directory)
    if set(directory.glob("checkpoint_step_*.pt")) != set(existing):
        raise ValueError("Invalid or ambiguous checkpoint entries in output directory.")
    metrics = directory / "training_metrics.csv"
    if resume_path is None:
        if existing or metrics.exists() or metrics.is_symlink():
            raise FileExistsError("Training output already exists; use a new directory or resume.")
    elif existing or require_local_resume:
        if not existing or Path(resume_path).resolve() != existing[-1].resolve():
            raise ValueError("Resume requires latest checkpoint in the output directory.")
    elif metrics.exists() or metrics.is_symlink():
        raise ValueError("Cannot resume into an output directory with unrelated metrics.")


def prune_checkpoints(directory: str | Path, keep_last: int | None) -> None:
    """Only remove standard complete checkpoints after a successful save."""
    if keep_last is None:
        return
    if type(keep_last) is not int or keep_last <= 0:
        raise ValueError("keep_last must be a positive integer or None.")
    for path in list_checkpoints(directory)[:-keep_last]:
        path.unlink()


def _require_sha256(value, label):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"Invalid {label} SHA256")


def read_parent_checkpoint(path: str | Path, tokenizer_sha256: str, *,
                           target_stage=None, parent_stage=None, scope=None,
                           expected_parent_sha256=None, expected_parent_steps=None,
                           expected_parent_dataset_sha256=None,
                           expected_parent_base_sha256=None,
                           expected_parent_template_version=None) -> tuple[dict, str]:
    """New task initialization, not resume. Default preserves legacy Base-only path."""
    legacy = target_stage is None
    pins = (parent_stage, scope, expected_parent_sha256, expected_parent_steps,
            expected_parent_dataset_sha256, expected_parent_base_sha256,
            expected_parent_template_version)
    if legacy:
        if any(v is not None for v in pins):
            raise ValueError("Explicit parent pins require target_stage")
    else:
        if (parent_stage, target_stage) not in {("base", "mid_training"),
                                                ("base", "sft"), ("mid_training", "sft")}:
            raise ValueError("Illegal parent stage transition")
        if scope not in ("pilot", "formal"):
            raise ValueError("Invalid training scope")
        _require_sha256(expected_parent_sha256, "parent")
        if type(expected_parent_steps) is not int or expected_parent_steps <= 0:
            raise ValueError("Expected parent step budget must be positive")
        if parent_stage == "mid_training":
            _require_sha256(expected_parent_dataset_sha256, "parent dataset")
            _require_sha256(expected_parent_base_sha256, "parent Base")
            if not isinstance(expected_parent_template_version, str) or not expected_parent_template_version:
                raise ValueError("Missing parent template identity")
        elif any(v is not None for v in pins[-3:]):
            raise ValueError("Mid lineage pins apply only to a Mid-training parent")
    with open(path, "rb") as file:
        fingerprint = hashlib.file_digest(file, "sha256").hexdigest()
        if not legacy and fingerprint != expected_parent_sha256:
            raise ValueError("Parent SHA256 mismatch")
        file.seek(0)
        checkpoint = torch.load(file, map_location="cpu", weights_only=True)
    task = checkpoint.get("task_identity")
    if legacy or parent_stage == "base":
        if task is not None:
            raise ValueError("SFT 初始化要求 Base Model Checkpoint。")
    else:
        if (not isinstance(task, dict) or task.get("stage") != "mid_training"
                or task.get("scope") != scope
                or task.get("objective") != "all_nonpadding_next_token_except_bos"
                or task.get("template_version") != expected_parent_template_version
                or task.get("parent_checkpoint_sha256") != expected_parent_base_sha256
                or checkpoint.get("dataset_sha256") != expected_parent_dataset_sha256):
            raise ValueError("Mid-training parent stage/scope/objective/lineage mismatch")
    if not tokenizer_sha256 or checkpoint.get("tokenizer_sha256") != tokenizer_sha256:
        raise ValueError("Base Checkpoint Tokenizer 身份不一致或缺失。")
    if not checkpoint.get("model_config") or "model" not in checkpoint:
        raise ValueError("Base Checkpoint 缺少模型配置或权重。")
    if not legacy:
        cfg = checkpoint.get("training_config")
        step = checkpoint.get("global_step")
        if (not isinstance(cfg, dict) or type(step) is not int
                or type(cfg.get("max_steps")) is not int
                or step != expected_parent_steps or cfg["max_steps"] != step):
            raise ValueError("Parent checkpoint has not completed its expected budget")
    return checkpoint, fingerprint
