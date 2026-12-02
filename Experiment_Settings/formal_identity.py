"""正式训练的验收和续训共用源码与运行环境身份。"""

import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform

import torch

from Step02_data.data09_dataset_manifest import sha256_file

ROOT = Path(__file__).resolve().parents[1]


def source_identity(root=ROOT):
    directories = [*root.glob("Step[0-9][0-9]_*"), root / "Experiment_Settings",
                   root / "Workflows", root / "Evaluation", root / "Test"]
    files = {path.name: sha256_file(path) for path in [root / "pyproject.toml", *root.glob("*.sh")]}
    for directory in directories:
        for path in directory.rglob("*"):
            if path.suffix in {".py", ".yaml", ".json"} and path.is_file():
                files[path.relative_to(root).as_posix()] = sha256_file(path)
    source_sha = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {"source_sha256": source_sha, "uv_lock_sha256": sha256_file(root / "uv.lock")}


def runtime_identity(world_size):
    """记录实际使用的训练库、CUDA 后端和 GPU。"""
    if torch.cuda.device_count() < world_size or not torch.distributed.is_nccl_available():
        raise RuntimeError("Formal training requires the accepted CUDA devices and NCCL.")
    gpus = []
    for index in range(world_size):
        props = torch.cuda.get_device_properties(index)
        gpus.append({"name": props.name, "memory_bytes": props.total_memory,
                     "capability": [props.major, props.minor]})
    try:
        triton = version("triton")
    except PackageNotFoundError:
        triton = None
    return {
        "python": platform.python_version(),
        "platform": [platform.system(), platform.machine()],
        "torch": str(torch.__version__),
        "numpy": version("numpy"),
        "tiktoken": version("tiktoken"),
        "triton": triton,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "nccl": list(torch.cuda.nccl.version()),
        "gpu": gpus,
        "triton_default_fp_fusion": os.environ.get("TRITON_DEFAULT_FP_FUSION"),
    }


def check_topology(world_size):
    if world_size != int(os.environ.get("LOCAL_WORLD_SIZE", "1")):
        raise ValueError("Formal training must use the accepted single-node torchrun topology.")
