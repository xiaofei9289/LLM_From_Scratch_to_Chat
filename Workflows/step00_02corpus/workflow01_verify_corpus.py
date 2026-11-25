"""使用少量真实语料验证 Step00 的完整流程，不依赖后续阶段。"""

import hashlib
import json
from pathlib import Path
from time import perf_counter

from Step00_corpus.corpus00_config import SourceConfig
from Step00_corpus.corpus01_sources import resolve_sources, labeled_documents
from Step00_corpus.corpus02_reader import iter_documents


# 仅用于功能验证，不作为正式训练语料。
# 如需验证本地文件，可将 train_source 改为本地文件路径。
SOURCE_CONFIG = SourceConfig(
    train_source=(
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/"
        "wikitext-2-raw-v1/train-00000-of-00001.parquet"
    ),
    download_dir=Path("datasets/verification/step00/downloads"),
    use_manifest=False,
    text_column="text",
    val_ratio=0.1,
    seed=42,
)


# 1. 流式统计文档数量、字符数量，并计算带划分标签的文档流指纹。
def summarize_documents(sources):
    stats = {
        "train": {"documents": 0, "characters": 0},
        "val": {"documents": 0, "characters": 0},
    }
    digest = hashlib.sha256()

    for split, text in labeled_documents(sources=sources):
        stats[split]["documents"] += 1
        stats[split]["characters"] += len(text)

        # JSON 记录保留文档边界、文本内容和划分标签。
        record = json.dumps([split, text], ensure_ascii=False)
        digest.update((record + "\n").encode("utf-8"))

    return stats, digest.hexdigest()


# 2. 记录源文件的路径、大小与修改时间，用于检查缓存是否被重写。
def file_snapshot(sources):
    files = sources.train_files + (sources.val_files or ())
    snapshot = []
    for path in files:
        info = path.stat()
        snapshot.append((path, info.st_size, info.st_mtime_ns))
    return snapshot


# 3. 独立读取原始文档，检查划分前后数量与字符总数是否一致。
def count_raw_documents(sources):
    files = sources.train_files + (sources.val_files or ())
    documents = 0
    characters = 0
    for text in iter_documents(
        list(files),
        text_column=sources.text_column,
        delimiter=sources.txt_delimiter,
    ):
        documents += 1
        characters += len(text)
    return documents, characters


# 4. 执行真实语料验证。
def main():
    start = perf_counter()
    print("=== Step00 - Corpus Functional Verification ===")
    print(f"Source: {SOURCE_CONFIG.train_source}")
    print(f"Seed: {SOURCE_CONFIG.seed}")
    print(f"Configured val_ratio: {SOURCE_CONFIG.val_ratio:.2%}")
    print("\nResolving sources (download if not cached)...", flush=True)

    sources = resolve_sources(SOURCE_CONFIG)
    snapshot = file_snapshot(sources)
    for path, size, _ in snapshot:
        print(f"File: {path} ({size:,} bytes)")

    stats, fingerprint = summarize_documents(sources)
    train = stats["train"]
    val = stats["val"]
    total_docs = train["documents"] + val["documents"]
    total_chars = train["characters"] + val["characters"]

    print("\n=== Corpus Statistics ===")
    for split, values in stats.items():
        print(f"{split}: {values['documents']:,} documents, "
              f"{values['characters']:,} characters")
    print(f"Total: {total_docs:,} documents, {total_chars:,} characters")
    if total_docs:
        print(f"Actual validation document ratio: {val['documents'] / total_docs:.2%}")
    print(f"Document stream SHA-256: {fingerprint}")

    raw_docs, raw_chars = count_raw_documents(sources)

    # 再次解析相同数据源并读取，验证重复运行的一致性。
    print("\nResolving and reading the same source again...", flush=True)
    repeated_sources = resolve_sources(SOURCE_CONFIG)
    repeated_snapshot = file_snapshot(repeated_sources)
    repeated_stats, repeated_fingerprint = summarize_documents(repeated_sources)

    checks = {
        "Source files are non-empty": bool(snapshot) and all(size > 0 for _, size, _ in snapshot),
        "Train and validation are both non-empty": train["documents"] > 0 and val["documents"] > 0,
        "Document and character totals are preserved": (total_docs, total_chars) == (raw_docs, raw_chars),
        "Repeated resolution leaves source files unchanged": sources == repeated_sources and snapshot == repeated_snapshot,
        "Document stream is reproducible": stats == repeated_stats and fingerprint == repeated_fingerprint,
    }

    print("\n=== Verification Results ===")
    for name, passed in checks.items():
        print(f"[{'PASS' if passed else 'FAIL'}] {name}")
    passed = sum(checks.values())
    print(f"Checks: {passed}/{len(checks)} passed")
    print(f"Elapsed: {perf_counter() - start:.2f}s")
    print(f"Functional Verification: {'PASSED' if all(checks.values()) else 'FAILED'}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
