"""离线准备不可变 SFT Dataset；复用 TokenBinWriter，新增对齐 Mask。"""
import argparse
import hashlib
import json
import tempfile
from contextlib import contextmanager, ExitStack
from pathlib import Path

import numpy as np

from Step02_data.data02_binary_writer import TokenBinWriter
from Step02_data.data03_indexed_corpus import IndexedTokenCorpus
from .post02_chat_template import TEMPLATE_VERSION, render_conversation


def sha256_file(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


class SFTSplitWriter:
    """写入已经编码的完整对话，同时保存对齐的 Mask 与统计。"""
    def __init__(self, writer, mask_file, context_length, vocab_size):
        self.vocab_size = vocab_size
        self.writer, self.mask_file, self.context_length = writer, mask_file, context_length
        self.stats = {"retained": 0, "too_long": 0, "duplicates": 0,
                      "supervised_tokens": 0, "tokens": 0}

    def append(self, ids, mask):
        if not 2 <= len(ids) <= self.context_length + 1 or len(ids) != len(mask):
            raise ValueError("Invalid encoded conversation length/mask")
        tokens = np.asarray(ids)
        if (tokens.ndim != 1 or not np.issubdtype(tokens.dtype, np.integer)
                or tokens.min() < 0 or tokens.max() >= self.vocab_size):
            raise ValueError("Token ID outside SFT vocabulary or invalid token array")
        flags = np.asarray(mask)
        if (flags.ndim != 1 or flags.dtype.kind not in "biu" or flags[0] != 0
                or not np.any(flags[1:]) or np.any((flags != 0) & (flags != 1))):
            raise ValueError("Invalid supervision mask")
        self.writer.append_document(ids)
        np.asarray(mask, dtype=np.uint8).tofile(self.mask_file)
        self.stats["retained"] += 1
        self.stats["tokens"] += len(ids)
        self.stats["supervised_tokens"] += int(flags[1:].sum())


@contextmanager
def open_sft_writers(root, tokenizer, context_length):
    """仅用于尚未发布的 staging 目录；调用方负责顺序、去重与划分。"""
    if not tokenizer.fingerprint or type(context_length) is not int or context_length < 1:
        raise ValueError("Require saved Tokenizer identity and positive context_length")
    root = Path(root)
    vocab_size = len(tokenizer.vocab)
    if not 0 < vocab_size <= 2**32 or set(tokenizer.vocab) != set(range(vocab_size)):
        raise ValueError("SFT requires contiguous Tokenizer vocabulary")
    root.mkdir()
    dtype = "uint16" if vocab_size <= 65536 else "uint32"
    with ExitStack() as stack:
        writers = {}
        for split in ("train", "val"):
            writer = stack.enter_context(TokenBinWriter(root / split, dtype=dtype,
                                         tokenizer_sha256=tokenizer.fingerprint))
            mask_file = stack.enter_context((root / f"{split}.mask.bin").open("wb"))
            writers[split] = SFTSplitWriter(writer, mask_file, context_length, vocab_size)
        yield writers


def _verify_split(root, split, tokenizer_sha256, context_length, stats):
    prefix = root / split
    meta = json.loads(Path(f"{prefix}.meta.json").read_text(encoding="utf-8"))
    if meta.get("tokenizer_sha256") != tokenizer_sha256:
        raise ValueError(f"SFT split Tokenizer identity mismatch: {split}")
    corpus = IndexedTokenCorpus(prefix)
    if (not len(corpus) or stats.get("retained") != len(corpus)
            or stats.get("tokens") != corpus.num_tokens):
        raise ValueError(f"SFT split metadata/statistics mismatch: {split}")
    lengths = np.diff(corpus.offsets)
    if np.any(lengths < 2) or np.any(lengths > context_length + 1):
        raise ValueError(f"Invalid SFT conversation length: {split}")
    if Path(f"{prefix}.mask.bin").stat().st_size != corpus.num_tokens:
        raise ValueError(f"SFT mask length mismatch: {split}")


def finalize_sft_data(root, tokenizer, context_length, writers, source_hashes):
    """所有文件关闭后发布 manifest；格式及字段顺序与原 sft_v1 相同。"""
    root = Path(root)
    manifest = {"format": "sft_v1", "template_version": TEMPLATE_VERSION,
                "tokenizer_sha256": tokenizer.fingerprint, "context_length": context_length,
                "files": {}, "splits": {}}
    for split in ("train", "val"):
        stats = dict(writers[split].stats)
        if not stats["retained"]:
            raise ValueError(f"No retained conversations in {split}")
        _verify_split(root, split, tokenizer.fingerprint, context_length, stats)
        stats["source_sha256"] = source_hashes[split]
        slots = stats["retained"] * context_length
        stats["padding_ratio"] = 1 - (stats["tokens"] - stats["retained"]) / slots
        stats["supervised_ratio"] = stats["supervised_tokens"] / slots
        manifest["splits"][split] = stats
    for path in sorted(root.iterdir()):
        manifest["files"][path.name] = sha256_file(path)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (root / "_SUCCESS").write_text("SFT_DATA_READY\n", encoding="utf-8")
    return manifest


def prepare_sft_data(train_path, val_path, output_dir, tokenizer, context_length):
    """原独立 train/val JSONL 接口保留；和正式 workflow 共用写入及发布逻辑。"""
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    train_hashes, source_hashes = set(), {}
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".sft-") as staging:
        root = Path(staging) / "dataset"
        with open_sft_writers(root, tokenizer, context_length) as writers:
            for split, source in (("train", train_path), ("val", val_path)):
                writer = writers[split]
                source_hash = hashlib.sha256()
                seen = set()
                with open(source, "rb") as raw:
                    for line_no, line in enumerate(raw, 1):
                        source_hash.update(line)
                        if not line.strip():
                            continue
                        try:
                            ids, mask = render_conversation(tokenizer, json.loads(line)["messages"])
                        except (KeyError, TypeError, ValueError) as exc:
                            raise ValueError(f"{split} line {line_no}: {exc}") from exc
                        if len(ids) > context_length + 1:
                            writer.stats["too_long"] += 1
                            continue
                        identity = hashlib.sha256(np.asarray(ids, dtype="<u4").tobytes()).digest()
                        if split == "val" and identity in train_hashes:
                            raise ValueError(f"train/val overlap at validation line {line_no}")
                        if identity in seen:
                            writer.stats["duplicates"] += 1
                            continue
                        seen.add(identity)
                        writer.append(ids, mask)
                if split == "train":
                    train_hashes = seen
                source_hashes[split] = source_hash.hexdigest()
        manifest = finalize_sft_data(root, tokenizer, context_length, writers, source_hashes)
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
    if set(manifest["splits"]) != {"train", "val"}:
        raise ValueError("Incomplete SFT split manifest")
    for split in ("train", "val"):
        _verify_split(root, split, tokenizer_sha256, context_length, manifest["splits"][split])
    return hashlib.sha256(raw).hexdigest()



def verify_post_training_data(root, tokenizer, context_length, *, stage, expected_sha256):
    """Verify pinned sft_v1 storage and actual mask objective; not just a name."""
    if stage not in ("mid_training", "sft"):
        raise ValueError("Invalid post-training stage")
    root = Path(root)
    digest = verify_sft_data(root, tokenizer.fingerprint, context_length)
    if digest != expected_sha256:
        raise ValueError("Dataset SHA256 mismatch")
    manifest = json.loads((root / "manifest.json").read_bytes())
    bos = tokenizer.encode_special("<|bos|>")
    roles = [tokenizer.encode_special(f"<|{name}|>") for name in
             ("user_start", "user_end", "assistant_start", "assistant_end")]
    for split in ("train", "val"):
        corpus = IndexedTokenCorpus(root / split)
        mask = np.memmap(root / f"{split}.mask.bin", dtype=np.uint8, mode="r")
        total = 0
        for index in range(len(corpus)):
            a, b = map(int, corpus.offsets[index:index + 2])
            ids, actual = corpus.tokens[a:b], mask[a:b]
            if ids.max() >= len(tokenizer.vocab):
                raise ValueError(f"Token outside vocabulary: {split}/{index}")
            if stage == "mid_training":
                expected = (ids != bos).astype(np.uint8)
                expected[0] = 0
            else:
                positions = np.flatnonzero(np.isin(ids, [bos, *roles]))
                markers = ids[positions].tolist()
                if (len(positions) < 5 or positions[0] != 0 or positions[-1] != len(ids)-1
                        or markers[0] != bos or (len(markers)-1) % 4
                        or markers[1:] != roles * ((len(markers)-1)//4)):
                    raise ValueError(f"Invalid SFT template: {split}/{index}")
                expected = np.zeros(len(ids), dtype=np.uint8)
                for k in range(1, len(positions), 4):
                    expected[positions[k+2]+1:positions[k+3]+1] = 1
            if not np.array_equal(actual, expected) or not expected[1:].any():
                raise ValueError(f"Objective mask mismatch: {split}/{index}")
            total += int(expected.sum())
        if total != manifest["splits"][split]["supervised_tokens"]:
            raise ValueError(f"Supervised token count mismatch: {split}")
    return digest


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
