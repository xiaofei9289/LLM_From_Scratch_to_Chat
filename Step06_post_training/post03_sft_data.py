"""离线准备不可变 SFT Dataset；复用 TokenBinWriter，新增对齐 Mask。"""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from Step02_data.data02_binary_writer import TokenBinWriter
from .post02_chat_template import TEMPLATE_VERSION, render_conversation


def sha256_file(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def prepare_sft_data(train_path, val_path, output_dir, tokenizer, context_length):
    if not tokenizer.fingerprint or type(context_length) is not int or context_length < 1:
        raise ValueError("Require saved Tokenizer identity and positive context_length")
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    dtype = "uint16" if max(tokenizer.vocab) <= 65535 else "uint32"
    manifest = {"format": "sft_v1", "template_version": TEMPLATE_VERSION,
                "tokenizer_sha256": tokenizer.fingerprint, "context_length": context_length,
                "files": {}, "splits": {}}
    train_hashes = set()
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".sft-") as staging:
        root = Path(staging) / "dataset"
        root.mkdir()
        for split, source in (("train", train_path), ("val", val_path)):
            stats = {"retained": 0, "too_long": 0, "duplicates": 0,
                     "supervised_tokens": 0, "tokens": 0}
            source_hash = hashlib.sha256()
            seen = set()
            with (TokenBinWriter(root / split, dtype=dtype, tokenizer_sha256=tokenizer.fingerprint) as writer,
                  (root / f"{split}.mask.bin").open("wb") as mask_file,
                  open(source, "rb") as raw):
                for line_no, line in enumerate(raw, 1):
                    source_hash.update(line)
                    if not line.strip():
                        continue
                    try:
                        ids, mask = render_conversation(tokenizer, json.loads(line)["messages"])
                    except (KeyError, TypeError, ValueError) as exc:
                        raise ValueError(f"{split} line {line_no}: {exc}") from exc
                    if len(ids) > context_length + 1:
                        stats["too_long"] += 1
                        continue
                    # 对编码后的完整对话去重，禁止 train/val 精确交叉。
                    identity = hashlib.sha256(np.asarray(ids, dtype="<u4").tobytes()).digest()
                    if split == "val" and identity in train_hashes:
                        raise ValueError(f"train/val overlap at validation line {line_no}")
                    if identity in seen:
                        stats["duplicates"] += 1
                        continue
                    seen.add(identity)
                    writer.append_document(ids)
                    np.asarray(mask, dtype=np.uint8).tofile(mask_file)
                    stats["retained"] += 1
                    stats["tokens"] += len(ids)
                    stats["supervised_tokens"] += sum(mask[1:])
            if not stats["retained"]:
                raise ValueError(f"No retained conversations in {split}")
            if split == "train":
                train_hashes = seen
            stats["source_sha256"] = source_hash.hexdigest()
            # 训练有效位置为 len(ids)-1；区分 padding 与非监督角色位置。
            slots = stats["retained"] * context_length
            stats["padding_ratio"] = 1 - (stats["tokens"] - stats["retained"]) / slots
            stats["supervised_ratio"] = stats["supervised_tokens"] / slots
            manifest["splits"][split] = stats
        for path in sorted(root.iterdir()):
            manifest["files"][path.name] = sha256_file(path)
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        (root / "_SUCCESS").write_text("SFT_DATA_READY\n", encoding="utf-8")
        if output.exists():
            raise FileExistsError(output)
        root.rename(output)
    return manifest


def verify_sft_data(root, tokenizer_sha256, context_length):
    root = Path(root)
    if not (root / "_SUCCESS").is_file():
        raise ValueError("Incomplete SFT dataset")
    raw = (root / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    if (manifest.get("format"), manifest.get("template_version"), manifest.get("tokenizer_sha256"),
            manifest.get("context_length")) != ("sft_v1", TEMPLATE_VERSION, tokenizer_sha256, context_length):
        raise ValueError("SFT dataset identity/config mismatch")
    expected = {f"{split}{suffix}" for split in ("train", "val")
                for suffix in (".bin", ".offsets.bin", ".meta.json", ".mask.bin")}
    if set(manifest["files"]) != expected:
        raise ValueError("Incomplete SFT file manifest")
    for name, digest in manifest["files"].items():
        if sha256_file(root / name) != digest:
            raise ValueError(f"SFT dataset fingerprint mismatch: {name}")
    return hashlib.sha256(raw).hexdigest()


def main():
    from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "val", "output", "tokenizer"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--context-length", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare_sft_data(args.train, args.val, args.output,
        ByteLevelBPETokenizer.load(args.tokenizer), args.context_length), indent=2))


if __name__ == "__main__":
    main()
