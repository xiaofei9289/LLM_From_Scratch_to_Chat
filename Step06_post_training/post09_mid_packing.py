"""Pack all-token conversations without dropping next-token targets."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
from Step02_data.data03_indexed_corpus import IndexedTokenCorpus
from Step02_data.data09_dataset_manifest import sha256_file
from .post03_sft_data import finalize_sft_data, open_sft_writers, verify_post_training_data


POLICY = "stream_overlap_1_bos_target_masked_v1"


def packed_blocks(documents, context):
    tokens, mask = np.empty(0, dtype="<u4"), np.empty(0, dtype="u1")
    for ids, flags in documents:
        tokens = np.concatenate((tokens, ids))
        mask = np.concatenate((mask, flags))
        while len(tokens) >= context + 1:
            block_mask = mask[:context + 1].copy()
            block_mask[0] = 0
            yield tokens[:context + 1], block_mask
            # The last Token is also the input at the next block's first position.
            tokens, mask = tokens[context:], mask[context:]
    if len(tokens) > 1:
        mask[0] = 0
        yield tokens, mask


class StreamIdentity:
    def __init__(self):
        self.tokens = hashlib.sha256()
        self.mask = hashlib.sha256()
        self.token_count = 0
        self.supervised_count = 0

    def add(self, tokens, mask):
        self.tokens.update(tokens.astype("<u4", copy=False).tobytes())
        self.mask.update(mask.tobytes())
        self.token_count += len(tokens)
        self.supervised_count += int(mask.sum(dtype=np.int64))

    def summary(self):
        return dict(stream_tokens=self.token_count, supervised_tokens=self.supervised_count,
                    stream_sha256=self.tokens.hexdigest(), mask_sha256=self.mask.hexdigest())


def _rows(corpus, order):
    mask = np.memmap(f"{corpus.prefix}.mask.bin", dtype="u1", mode="r")
    for index in order:
        start, end = corpus.document_bounds(int(index))
        yield corpus.tokens[start:end], mask[start:end]


def _pack_split(source, split, writer, context, bos, seed):
    corpus = IndexedTokenCorpus(source / split)
    order = np.random.default_rng(seed).permutation(len(corpus)) if split == "train" else np.arange(len(corpus))
    original = StreamIdentity()

    def conversations():
        for ids, mask in _rows(corpus, order):
            if ids[0] != bos or not mask[1:].all():
                raise ValueError("Packing requires unpacked All-token conversations.")
            original.add(ids, mask)
            yield ids, mask

    for ids, mask in packed_blocks(conversations(), context):
        writer.append(ids, mask)
    order_sha = hashlib.sha256(order.astype("<u8").tobytes()).hexdigest()
    return original.summary(), order_sha


def _readback(prefix, context):
    corpus = IndexedTokenCorpus(prefix)
    result = StreamIdentity()
    previous = None
    for index, (ids, mask) in enumerate(_rows(corpus, range(len(corpus)))):
        if index < len(corpus) - 1 and len(ids) != context + 1:
            raise ValueError("Packing boundary length mismatch.")
        if previous is not None and ids[0] != previous:
            raise ValueError("Packing overlap mismatch.")
        skip = int(previous is not None)
        result.add(ids[skip:], mask[skip:])
        previous = ids[-1]
    return result.summary()


def pack_mid_dataset(source, output, tokenizer, context, *, expected_sha256, seed=42):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists() or output.is_relative_to(source):
        raise FileExistsError(output)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Invalid packing seed.")
    verify_post_training_data(source, tokenizer, context, stage="mid_training", expected_sha256=expected_sha256)
    bos = tokenizer.encode_special("<|bos|>")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".mid-packing-") as tmp:
        staged = Path(tmp) / "dataset"
        reports, source_hashes = {}, {}
        with open_sft_writers(staged, tokenizer, context) as writers:
            for split, writer in writers.items():
                before, order_sha = _pack_split(source, split, writer, context, bos, seed)
                source_hashes[split] = hashlib.sha256(
                    f"{expected_sha256}:{split}:{POLICY}:{order_sha}".encode()
                ).hexdigest()
                reports[split] = dict(before, order_sha256=order_sha, blocks=writer.stats["retained"])
        finalize_sft_data(staged, tokenizer, context, writers, source_hashes, stage="mid_training")
        for split, report in reports.items():
            actual = _readback(staged / split, context)
            if any(report[name] != value for name, value in actual.items()):
                raise ValueError(f"Packed stream readback mismatch: {split}")
            report["readback_pass"] = True
        digest = sha256_file(staged / "manifest.json")
        if output.exists():
            raise FileExistsError(output)
        staged.rename(output)
    return dict(policy=POLICY, source_manifest_sha256=expected_sha256, packed_manifest_sha256=digest,
                stream_digest_encoding="uint32_le", context_length=context, seed=seed, splits=reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "output", "tokenizer", "source-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--context-length", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = pack_mid_dataset(args.source, args.output, ByteLevelBPETokenizer.load(args.tokenizer),
                              args.context_length, expected_sha256=args.source_sha256, seed=args.seed)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
