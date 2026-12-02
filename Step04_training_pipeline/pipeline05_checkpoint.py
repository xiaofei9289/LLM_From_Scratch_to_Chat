"""单一版本的训练 Checkpoint。"""

import hashlib
import random
import re
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch


def tokenizer_fingerprint(path: str | Path | None) -> str | None:
    """独立查询磁盘文件指纹；训练与推理身份应使用已读取内容的指纹。"""
    if path is None:
        return None

    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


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


CHECKPOINT_FORMAT = "gpt_checkpoint_v2"


def read_checkpoint(source):
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("format") != CHECKPOINT_FORMAT:
        raise ValueError("Unsupported checkpoint format. Train a new model.")
    return checkpoint


def load_model_weights(model, weights):
    expected = model.state_dict()
    if set(weights) != set(expected) or any(
        not isinstance(weights[name], torch.Tensor) or weights[name].shape != tensor.shape
        for name, tensor in expected.items()
    ):
        raise ValueError("Checkpoint model state keys or shapes mismatch.")
    if model.config.tie_weights:
        embedding, head = weights["embedding"], weights["lm_head.weight"]
        if embedding.dtype != head.dtype or not torch.equal(embedding, head):
            raise ValueError("Checkpoint tied weights disagree: embedding / lm_head")
    model.load_state_dict(weights)


def save_checkpoint(
    path, model, optimizers, global_step, train_config=None,
    dataset_sha256=None, tokenizer_sha256=None, *,
    rank_rng_states=None, task_identity=None, formal_identity=None,
):
    if train_config is not None and train_config.tokenizer_path is not None and not tokenizer_sha256:
        raise ValueError("Checkpoint requires a verified Tokenizer identity.")
    device = next(model.parameters()).device
    states = rank_rng_states if rank_rng_states is not None else [capture_rng_state(device)]
    checkpoint = dict(
        format=CHECKPOINT_FORMAT,
        model=model.state_dict(),
        model_config=asdict(model.config),
        training_config=asdict(train_config) if train_config is not None else None,
        optimizers={name: opt.state_dict() for name, opt in optimizers.items()},
        global_step=global_step,
        world_size=len(states),
        device_type=device.type,
        rank_rng_states=states,
        tokenizer_sha256=tokenizer_sha256,
        dataset_sha256=dataset_sha256,
        task_identity=task_identity if task_identity is not None else base_task(),
    )

    if formal_identity is not None:
        checkpoint["formal_identity"] = formal_identity

    # 同一目录内替换，读者只会看到完整文件。
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".checkpoint-") as directory:
        temp_path = Path(directory) / path.name
        torch.save(checkpoint, temp_path)
        temp_path.replace(path)


def load_checkpoint(
    path, model, optimizers, train_config=None, dataset_sha256=None,
    tokenizer_sha256=None, *, world_size=1, dp_rank=0,
    task_identity=None, formal_identity=None,
):
    checkpoint = read_checkpoint(path)
    if checkpoint.get("formal_identity") != formal_identity:
        raise ValueError("Formal training identity differs from Checkpoint.")
    if task_identity is None:
        task_identity = base_task()
    if checkpoint["task_identity"] != task_identity:
        raise ValueError("训练阶段或任务身份与 Checkpoint 不一致。")
    step = checkpoint["global_step"]
    if type(step) is not int or step < 0 or (train_config is not None and step > train_config.max_steps):
        raise ValueError("Invalid Checkpoint global_step.")
    device = next(model.parameters()).device
    if (checkpoint["world_size"], checkpoint["device_type"]) != (world_size, device.type):
        raise ValueError("Checkpoint world_size or device type mismatch.")
    for key, current, label in (
        ("model_config", asdict(model.config), "模型配置"),
        ("tokenizer_sha256", tokenizer_sha256, "Tokenizer"),
        ("dataset_sha256", dataset_sha256, "训练数据或索引"),
    ):
        if checkpoint[key] != current:
            raise ValueError(f"{label} 与 Checkpoint 不一致。")
    current_config = asdict(train_config) if train_config is not None else {}
    saved_config = checkpoint["training_config"] or {}
    for name in (current_config.keys() | saved_config.keys()) - {"checkpoint_dir", "tokenizer_path", "log_csv", "log_interval"}:
        if name not in current_config or name not in saved_config or saved_config[name] != current_config[name]:
            raise ValueError(f"训练配置 {name} 与 Checkpoint 不一致。")

    saved_optimizers = checkpoint["optimizers"]
    if saved_optimizers.keys() != optimizers.keys():
        raise ValueError("Checkpoint optimizer names mismatch.")
    for name, optimizer in optimizers.items():
        groups = saved_optimizers[name]["param_groups"]
        counts = [len(group["params"]) for group in groups]
        if counts != [len(group["params"]) for group in optimizer.param_groups]:
            raise ValueError(f"Checkpoint optimizer parameter groups mismatch: {name}")

    states = checkpoint["rank_rng_states"]
    if type(dp_rank) is not int or not 0 <= dp_rank < world_size:
        raise ValueError("Invalid Checkpoint dp_rank.")
    if len(states) != world_size:
        raise ValueError("Checkpoint 缺少完整的各 Rank RNG 状态。")
    rng = states[dp_rank]
    if set(rng) != {"python", "numpy", "torch", "cuda"} or len(rng["cuda"]) != int(device.type == "cuda"):
        raise ValueError("Invalid Checkpoint RNG state.")
    # 用独立生成器检查 RNG 内容，确认之后才写入训练状态。
    random.Random().setstate(rng["python"])
    name, keys, pos, has_gauss, cached = rng["numpy"]
    np.random.RandomState().set_state((name, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached))
    torch.Generator().set_state(rng["torch"])

    load_model_weights(model, checkpoint["model"])
    for name, optimizer in optimizers.items():
        optimizer.load_state_dict(saved_optimizers[name])
    restore_rng_state(rng, device)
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


BASE_OBJECTIVE = "fixed_length_next_token"
MID_OBJECTIVE = "all_nonpadding_next_token_except_bos"
SFT_OBJECTIVE = "assistant_only"


def base_task(scope="pilot"):
    if scope not in ("pilot", "formal"):
        raise ValueError("Training scope must be pilot or formal.")
    return dict(stage="base", scope=scope, objective=BASE_OBJECTIVE)


def read_parent_checkpoint(
    path, tokenizer_sha256, *, parent_stage, scope, expected_sha256=None,
    expected_steps=None, expected_dataset_sha256=None, expected_base_sha256=None,
    template_version=None,
):
    """Read a completed parent. The plan creator can discover its hash and step budget."""
    with open(path, "rb") as file:
        fingerprint = hashlib.file_digest(file, "sha256").hexdigest()
        if expected_sha256 is not None and fingerprint != expected_sha256:
            raise ValueError("Parent checkpoint SHA256 mismatch.")
        file.seek(0)
        checkpoint = read_checkpoint(file)

    task = checkpoint["task_identity"]
    objective = {"base": BASE_OBJECTIVE, "mid_training": MID_OBJECTIVE}.get(parent_stage)
    if (not isinstance(task, dict) or objective is None or scope not in ("pilot", "formal") or
            (task.get("stage"), task.get("scope"), task.get("objective")) !=
            (parent_stage, scope, objective)):
        raise ValueError("Parent checkpoint stage, scope or objective mismatch.")
    if not tokenizer_sha256 or checkpoint["tokenizer_sha256"] != tokenizer_sha256:
        raise ValueError("Parent checkpoint Tokenizer identity mismatch.")
    step = checkpoint["global_step"]
    budget = (checkpoint["training_config"] or {}).get("max_steps")
    if (type(step) is not int or step < 1 or type(budget) is not int or step != budget
            or (expected_steps is not None and step != expected_steps)):
        raise ValueError("Parent checkpoint has not completed its expected step budget.")
    if parent_stage == "mid_training" and (
        not expected_dataset_sha256 or not expected_base_sha256 or not template_version
        or checkpoint["dataset_sha256"] != expected_dataset_sha256
        or task.get("parent_checkpoint_sha256") != expected_base_sha256
        or task.get("template_version") != template_version
    ):
        raise ValueError("Mid-training parent dataset, Base lineage or template mismatch.")
    return checkpoint, fingerprint
