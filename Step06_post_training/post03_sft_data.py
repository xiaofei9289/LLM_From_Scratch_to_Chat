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
from Step02_data.data09_dataset_manifest import (
    check_dataset_files, read_dataset_manifest, sha256_file, write_dataset_manifest,
)
from .post02_chat_template import TEMPLATE_VERSION, render_conversation


MASKED_FORMAT = "masked_dataset_v1"
POST_TRAINING_STAGES = ("mid_training", "sft")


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
        self.writer.append_document(tokens)
        flags.astype(np.uint8, copy=False).tofile(self.mask_file)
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
    corpus = IndexedTokenCorpus(prefix)
    if corpus.tokenizer_sha256 != tokenizer_sha256:
        raise ValueError(f"SFT split Tokenizer identity mismatch: {split}")
    if (not len(corpus) or stats.get("retained") != len(corpus)
            or stats.get("tokens") != corpus.num_tokens):
        raise ValueError(f"SFT split metadata/statistics mismatch: {split}")
    lengths = np.diff(corpus.offsets)
    if np.any(lengths < 2) or np.any(lengths > context_length + 1):
        raise ValueError(f"Invalid SFT conversation length: {split}")
    if Path(f"{prefix}.mask.bin").stat().st_size != corpus.num_tokens:
        raise ValueError(f"SFT mask length mismatch: {split}")
    return corpus


def finalize_sft_data(root, tokenizer, context_length, writers, source_hashes, *, stage="sft"):
    """所有文件关闭后发布带模板身份的 manifest。"""
    root = Path(root)
    if stage not in POST_TRAINING_STAGES:
        raise ValueError("Invalid post-training stage")
    manifest = {"format": MASKED_FORMAT, "stage": stage, "template_version": TEMPLATE_VERSION,
                "tokenizer_sha256": tokenizer.fingerprint, "context_length": context_length, "splits": {}}
    for split in ("train", "val"):
        stats = dict(writers[split].stats)
        if not stats["retained"]:
            raise ValueError(f"No retained conversations in {split}")
        corpus = _verify_split(root, split, tokenizer.fingerprint, context_length, stats)
        _verify_objective(corpus, tokenizer, stage, stats, split)
        stats["source_sha256"] = source_hashes[split]
        slots = stats["retained"] * context_length
        stats["padding_ratio"] = 1 - (stats["tokens"] - stats["retained"]) / slots
        stats["supervised_ratio"] = stats["supervised_tokens"] / slots
        manifest["splits"][split] = stats
    return write_dataset_manifest(root, manifest, (path.name for path in root.iterdir()))


def prepare_sft_data(train_path, val_path, output_dir, tokenizer, context_length, *, stage="sft"):
    """Encode separate conversation splits for either post-training objective."""
    if stage not in POST_TRAINING_STAGES:
        raise ValueError("Invalid post-training stage")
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
                        if stage == "mid_training":
                            mask = [0] + [1] * (len(ids) - 1)
                        writer.append(ids, mask)
                if split == "train":
                    train_hashes = seen
                source_hashes[split] = source_hash.hexdigest()
        manifest = finalize_sft_data(root, tokenizer, context_length, writers, source_hashes, stage=stage)
        if output.exists():
            raise FileExistsError(output)
        root.rename(output)
    return manifest


def _verify_objective(corpus, tokenizer, stage, stats, split):
    bos = tokenizer.encode_special("<|bos|>")
    mask = np.memmap(f"{corpus.prefix}.mask.bin", dtype=np.uint8, mode="r")
    roles = None
    if stage == "sft":
        roles = [tokenizer.encode_special(f"<|{name}|>") for name in
                 ("user_start", "user_end", "assistant_start", "assistant_end")]

    total = 0
    for index in range(len(corpus)):
        start, end = corpus.document_bounds(index)
        ids, actual = corpus.tokens[start:end], mask[start:end]
        if ids.max() >= len(tokenizer.vocab):
            raise ValueError(f"Token outside vocabulary: {split}/{index}")
        if roles is None:
            expected = ids != bos
            expected[0] = False
        else:
            positions = np.flatnonzero(np.isin(ids, [bos, *roles]))
            markers = ids[positions].tolist()
            turns, remainder = divmod(len(markers) - 1, 4)
            if (turns < 1 or remainder or positions[0] != 0 or positions[-1] != len(ids) - 1
                    or markers != [bos] + roles * turns):
                raise ValueError(f"Invalid SFT template: {split}/{index}")
            expected = np.zeros(len(ids), dtype=bool)
            for assistant_start, assistant_end in zip(positions[3::4], positions[4::4], strict=True):
                expected[assistant_start + 1:assistant_end + 1] = True

        if not np.array_equal(actual, expected) or not expected.any():
            raise ValueError(f"Objective mask mismatch: {split}/{index}")
        total += int(expected.sum())
    if total != stats["supervised_tokens"]:
        raise ValueError(f"Supervised token count mismatch: {split}")


def _verify_data(root, tokenizer_sha256, context_length, stage, *, tokenizer=None, expected_sha256=None):
    root = Path(root)
    manifest, fingerprint = read_dataset_manifest(root, MASKED_FORMAT)
    if expected_sha256 is not None and fingerprint != expected_sha256:
        raise ValueError("Post-training dataset SHA256 mismatch.")
    if (manifest.get("stage"), manifest.get("template_version"),
        manifest.get("tokenizer_sha256"), manifest.get("context_length")) != (
        stage, TEMPLATE_VERSION, tokenizer_sha256, context_length,
    ):
        raise ValueError("SFT dataset identity/config mismatch")
    expected = {f"{split}{suffix}" for split in ("train", "val")
                for suffix in (".bin", ".offsets.bin", ".meta.json", ".mask.bin")}
    if set(manifest["files"]) != expected:
        raise ValueError("Incomplete SFT file manifest")
    check_dataset_files(root, manifest, expected)
    if set(manifest["splits"]) != {"train", "val"}:
        raise ValueError("Incomplete SFT split manifest")
    for split, stats in manifest["splits"].items():
        corpus = _verify_split(root, split, tokenizer_sha256, context_length, stats)
        if tokenizer is not None:
            _verify_objective(corpus, tokenizer, stage, stats, split)
    return fingerprint


def verify_sft_data(root, tokenizer_sha256, context_length):
    """Verify a published SFT artifact against a Tokenizer identity."""
    return _verify_data(root, tokenizer_sha256, context_length, "sft")


def verify_post_training_data(root, tokenizer, context_length, *, stage, expected_sha256):
    """Verify both the pinned artifact and the actual training objective."""
    if stage not in POST_TRAINING_STAGES:
        raise ValueError("Invalid post-training stage")
    if not expected_sha256:
        raise ValueError("Expected post-training dataset SHA256 is required.")
    return _verify_data(root, tokenizer.fingerprint, context_length, stage,
                        tokenizer=tokenizer, expected_sha256=expected_sha256)


def main():
    from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "val", "output", "tokenizer"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--context-length", type=int, required=True)
    parser.add_argument("--stage", choices=POST_TRAINING_STAGES, default="sft")
    args = parser.parse_args()
    print(json.dumps(prepare_sft_data(args.train, args.val, args.output,
        ByteLevelBPETokenizer.load(args.tokenizer), args.context_length, stage=args.stage), indent=2))


if __name__ == "__main__":
    main()
