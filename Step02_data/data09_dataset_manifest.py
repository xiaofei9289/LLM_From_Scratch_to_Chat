"""Publish and verify immutable token datasets."""

import hashlib
import json
from pathlib import Path


from Step00_corpus.corpus05_shard_cache import file_sha256 as sha256_file


def write_dataset_manifest(root, metadata, files):
    """文件关闭后记录已发布的数据身份。调用方负责原子发布目录。"""
    root = Path(root)
    manifest = {**metadata, "files": {name: sha256_file(root / name) for name in sorted(files)}}
    (root / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2), encoding="utf-8")
    (root / "_SUCCESS").touch()
    return manifest


def read_dataset_manifest(root, format_name):
    root = Path(root)
    if not (root / "_SUCCESS").is_file():
        raise ValueError(f"Incomplete dataset: {root}")
    raw = (root / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    if manifest.get("format") != format_name:
        raise ValueError(f"Unexpected dataset format: {root}")
    return manifest, hashlib.sha256(raw).hexdigest()


def check_dataset_files(root, manifest, files):
    """训练开始时核对实际文件，避免仅依赖 manifest 中记录的值。"""
    root = Path(root)
    for name in files:
        if name not in manifest["files"] or sha256_file(root / name) != manifest["files"][name]:
            raise ValueError(f"Dataset fingerprint mismatch: {name}")


PRETRAIN_FORMAT = "pretrain_dataset_v1"


def pretraining_files(split, *, indexed=True):
    files = [f"{split}.{suffix}" for suffix in ("bin", "offsets.bin", "meta.json")]
    if indexed:
        files += [f"indices/{split}_{kind}_idx.npy" for kind in ("document", "sample", "shuffle")]
        files.append(f"indices/{split}_index_meta.json")
    return files


def publish_pretraining(root, tokenizer_sha256, context_length, *, validation):
    files = pretraining_files("train") + pretraining_files("val", indexed=validation)
    return write_dataset_manifest(root, dict(
        format=PRETRAIN_FORMAT, tokenizer_sha256=tokenizer_sha256,
        context_length=context_length, validation=validation,
    ), files)


def dataset_fingerprint(root, include_validation=False, *, tokenizer_sha256=None, context_length=None):
    manifest, _ = read_dataset_manifest(root, PRETRAIN_FORMAT)
    if tokenizer_sha256 is not None and manifest["tokenizer_sha256"] != tokenizer_sha256:
        raise ValueError("Dataset 与当前 Tokenizer 不一致。")
    if context_length is not None and manifest["context_length"] != context_length:
        raise ValueError("Dataset context_length differs from the model.")
    if include_validation and not manifest["validation"]:
        raise ValueError("Requested validation has no usable samples.")
    files = pretraining_files("train")
    if include_validation:
        files += pretraining_files("val")
    check_dataset_files(root, manifest, files)
    if tokenizer_sha256 is not None:
        for split in (("train", "val") if include_validation else ("train",)):
            metadata = json.loads((Path(root) / f"{split}.meta.json").read_bytes())
            if metadata["tokenizer_sha256"] != tokenizer_sha256:
                raise ValueError(f"{split} 数据与当前 Tokenizer 不一致。")
    identity = {name: manifest["files"][name] for name in files}
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()
