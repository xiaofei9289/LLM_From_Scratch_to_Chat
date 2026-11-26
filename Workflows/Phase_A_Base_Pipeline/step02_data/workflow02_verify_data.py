"""Step02 真实语料功能验证：复用 Step00 缓存与 Step01 验收词表。"""

import argparse
import hashlib
import json
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from Step00_corpus.corpus00_config import SourceConfig
from Step00_corpus.corpus01_sources import labeled_documents, resolve_sources
from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
from Step02_data.data00_config import DataConfig
from Step02_data.data07_prepare_dataset import prepare_dataset
from Step02_data.data03_indexed_corpus import IndexedTokenCorpus
from Step02_data.data05_get_dataset import GPTDataset
from Step02_data.data06_data_loader import build_dataloader, build_cyclic_dataloader


ROOT = Path(__file__).resolve().parents[3]
SOURCE = (
    "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/"
    "wikitext-2-raw-v1/train-00000-of-00001.parquet"
)
TOKENIZER_PATH = ROOT / "outputs/verification/step01/tokenizer.json"
EXPECTED_SHA256 = "cf0c11bcced4df684f3cf58d63f6b8327ce600bb078a3d31ae15376d79ee6e6e"
SEED = 42
TRAIN_LIMIT = 1000
VAL_LIMIT = 100
CONTEXT_LENGTH = 128
BATCH_SIZE = 4


def check(results, name, ok):
    """记录验收条件；任何失败最终返回非零退出码。"""
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")


def verify_split(split, texts, tokenizer, output_dir, results):
    """独立构造参考 Token 流，验证磁盘产物和全部 Dataset 样本。"""
    corpus = IndexedTokenCorpus(output_dir / split)
    dataset = GPTDataset(corpus, output_dir / "indices", CONTEXT_LENGTH, prefix=split)
    meta = json.loads((output_dir / f"{split}.meta.json").read_text(encoding="utf-8"))
    bos = tokenizer.encode_special("<|bos|>")
    # 使用逐篇编码作为参考，独立于 Data Preparation 的批量编码。
    expected_docs = [[bos] + tokenizer.encode_ordinary(text) for text in texts]
    lengths = np.array([len(doc) for doc in expected_docs], dtype=np.int64)
    expected_offsets = np.concatenate(([0], np.cumsum(lengths)))
    expected_tokens = int(expected_offsets[-1])
    expected_samples = (expected_tokens - 1) // CONTEXT_LENGTH
    print(f"\n--- {split.upper()} ---")
    print(f"Documents: {len(corpus)} | Tokens: {corpus.num_tokens:,} | Samples: {len(dataset):,}")
    print(f"Storage dtype: {meta['dtype']} | Token file: {(output_dir / f'{split}.bin').stat().st_size:,} bytes")

    check(results, f"{split}: document and token counts; metadata identity",
          len(corpus) == len(texts) and corpus.num_tokens == expected_tokens
          and meta["tokenizer_sha256"] == tokenizer.fingerprint and meta["dtype"] == "uint16")
    check(results, f"{split}: binary sizes, offsets and memmap storage",
          (output_dir / f"{split}.bin").stat().st_size == 2 * expected_tokens
          and (output_dir / f"{split}.offsets.bin").stat().st_size == 8 * (len(texts) + 1)
          and np.array_equal(corpus.offsets, expected_offsets)
          and all(isinstance(a, np.memmap) for a in (corpus.tokens, corpus.offsets,
                   dataset.document_idx, dataset.sample_idx, dataset.shuffle_idx)))
    check(results, f"{split}: every stored document matches ordinary encoding + BOS",
          len(corpus) == len(expected_docs) and all(
              corpus.get_document(i).tolist() == doc for i, doc in enumerate(expected_docs)))

    # 重建索引期望值，不调用被测 Index Builder。
    doc_order = np.arange(len(texts), dtype=np.int64)
    sample_order = np.arange(expected_samples, dtype=np.int64)
    if split == "train":
        np.random.default_rng(SEED).shuffle(doc_order)
        np.random.default_rng(SEED).shuffle(sample_order)
    logical_offsets = np.concatenate(([0], np.cumsum(lengths[doc_order])))
    boundaries = np.arange(expected_samples + 1, dtype=np.int64) * CONTEXT_LENGTH
    positions = np.searchsorted(logical_offsets, boundaries, side="right") - 1
    expected_index = np.column_stack((positions, boundaries - logical_offsets[positions]))
    check(results, f"{split}: three indices and sample count",
          len(dataset) == expected_samples
          and np.array_equal(dataset.document_idx, doc_order)
          and np.array_equal(dataset.sample_idx, expected_index)
          and np.array_equal(dataset.shuffle_idx, sample_order))

    # 小规模验证允许在内存中拼接参考流；正式数据流水线仍使用 Memmap。
    stream = np.concatenate([np.asarray(expected_docs[i], dtype=np.int64) for i in doc_order])
    samples_ok = len(dataset) == expected_samples
    cross_document = 0
    for i, sample_id in enumerate(sample_order):
        if not samples_ok:
            break
        start = int(sample_id) * CONTEXT_LENGTH
        reference = stream[start:start + CONTEXT_LENGTH + 1]
        x, y = dataset[i]
        samples_ok = (x.shape == y.shape == (CONTEXT_LENGTH,)
                      and x.dtype == y.dtype == torch.long
                      and np.array_equal(x.numpy(), reference[:-1])
                      and np.array_equal(y.numpy(), reference[1:]))
        cross_document += int(positions[sample_id] != positions[sample_id + 1])
    check(results, f"{split}: all X/Y samples match reference token stream", samples_ok)
    print(f"Cross-document samples checked: {cross_document}")
    return dataset


def verify_loaders(train, val, results):
    print("\n--- DataLoader ---")
    finite = build_dataloader(val, batch_size=BATCH_SIZE, num_workers=0)
    single = list(islice(finite, 3))
    worker = list(islice(build_dataloader(val, batch_size=BATCH_SIZE, num_workers=2), 3))
    check(results, "Validation: single-process and two-worker batches agree",
          bool(single) and len(single) == len(worker) and all(
              torch.equal(x, a) and torch.equal(y, b)
              for (x, y), (a, b) in zip(single, worker)))
    # 从最后一个样本开始，验证跨过 Dataset 末尾时不会丢弃样本。
    cyclic = build_cyclic_dataloader(train, batch_size=BATCH_SIZE, num_workers=0, seed=SEED)
    start = len(train) - 1
    cyclic.batch_sampler.start_position = start
    x, y = next(iter(cyclic))
    expected = [train[(start + i) % len(train)] for i in range(BATCH_SIZE)]
    check(results, "Training: cyclic batch wraps around dataset tail",
          torch.equal(x, torch.stack([a for a, _ in expected]))
          and torch.equal(y, torch.stack([b for _, b in expected])))
    check(results, "Training: batch shape, dtype and next-token alignment",
          x.shape == y.shape == (BATCH_SIZE, CONTEXT_LENGTH)
          and x.dtype == y.dtype == torch.long and torch.equal(x[:, 1:], y[:, :-1]))
    print(f"Training batch: X={list(x.shape)}, Y={list(y.shape)}, dtype={x.dtype}")
    print(f"Example X[:16]: {x[0, :16].tolist()}")
    print(f"Example Y[:16]: {y[0, :16].tolist()}")


def main(version):
    started = perf_counter()
    results = []
    output_dir = ROOT / "outputs/verification/step02" / f"v{version:03d}"
    print("=== Step02 - Data Pipeline Functional Verification ===")
    print(f"Source: {SOURCE}\nSeed: {SEED}\nConfigured val_ratio: 10.00%")
    print(f"Train / validation document limits: {TRAIN_LIMIT} / {VAL_LIMIT}")
    print(f"Context length: {CONTEXT_LENGTH}\nBatch size: {BATCH_SIZE}\nDevice: CPU")
    print(f"Tokenizer: {TOKENIZER_PATH}\nDataset output: {output_dir}")
    if output_dir.exists():
        raise FileExistsError(f"Dataset version already exists: {output_dir}; use a new --version.")

    tokenizer = ByteLevelBPETokenizer.load(TOKENIZER_PATH)
    print(f"Vocabulary size: {len(tokenizer.vocab)}\nTokenizer SHA-256: {tokenizer.fingerprint}")
    check(results, "Step01 verified tokenizer identity",
          tokenizer.fingerprint == EXPECTED_SHA256
          and tokenizer.fingerprint == hashlib.sha256(TOKENIZER_PATH.read_bytes()).hexdigest()
          and len(tokenizer.vocab) == 1024)
    if not all(results):
        print("Functional Verification: FAILED (Step01 artifact differs from acceptance record)")
        return 1

    sources = resolve_sources(SourceConfig(
        train_source=SOURCE, download_dir=ROOT / "datasets/verification/step00/downloads",
        use_manifest=False, seed=SEED, val_ratio=0.1,
    ))
    print(f"Source file: {sources.train_files[0]}")
    texts = {"train": [], "val": []}
    for split, text in labeled_documents(TRAIN_LIMIT, VAL_LIMIT, sources=sources):
        if text:
            texts[split].append(text)
    check(results, "Requested train and validation documents are available",
          len(texts["train"]) == TRAIN_LIMIT and len(texts["val"]) == VAL_LIMIT)
    check(results, "No identical text shared across selected train and validation documents",
          set(texts["train"]).isdisjoint(texts["val"]))
    if not all(results):
        print("Functional Verification: FAILED (source checks)")
        return 1

    prepare_dataset(DataConfig(train_limit=TRAIN_LIMIT, val_limit=VAL_LIMIT,
                               context_length=CONTEXT_LENGTH, output_dir=output_dir,
                               tokenizer_path=TOKENIZER_PATH), sources=sources)
    check(results, "Dataset publication marker exists", (output_dir / "_SUCCESS").is_file())
    train = verify_split("train", texts["train"], tokenizer, output_dir, results)
    val = verify_split("val", texts["val"], tokenizer, output_dir, results)
    verify_loaders(train, val, results)
    check(results, "Step01 tokenizer file unchanged",
          hashlib.sha256(TOKENIZER_PATH.read_bytes()).hexdigest() == EXPECTED_SHA256)
    print(f"\nChecks: {sum(results)}/{len(results)} passed")
    print(f"Elapsed: {perf_counter() - started:.2f}s")
    print(f"Functional Verification: {'PASSED' if all(results) else 'FAILED'}")
    return 0 if all(results) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=int, default=1, help="New dataset version number (default: 1).")
    args = parser.parse_args()
    if args.version < 1:
        parser.error("--version must be positive")
    raise SystemExit(main(args.version))
