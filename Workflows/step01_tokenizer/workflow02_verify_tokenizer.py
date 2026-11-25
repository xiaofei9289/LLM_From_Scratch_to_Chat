"""使用少量真实语料验证 Step01 Tokenizer，不依赖 Step02 及后续阶段。"""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from Step00_corpus.corpus00_config import SourceConfig
from Step00_corpus.corpus01_sources import resolve_sources, labeled_documents
from Step01_tokenizer.tokenizer00_config import TokenizerConfig
from Step01_tokenizer.tokenizer01_bpe_core import SPECIAL_TOKENS
from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
from Step01_tokenizer.tokenizer04_train_tokenizer import (
    limited_documents,
    train_tokenizer,
)


# 与 Step00 功能验证使用相同的 URL、缓存目录及划分配置。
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
TOKENIZER_CONFIG = TokenizerConfig(
    max_chars=300_000,
    doc_cap=2_000,
    vocab_size=1_024,
)
OUTPUT_PATH = Path("outputs/verification/step01/tokenizer.json")
VAL_LIMIT = 100


# 1. 只消费 Train 文档，复用核心代码的字符限制。
#    小规模验证保留这批受限文本，以便统计和重复训练；不加载整个语料。
def get_training_texts(sources):
    documents = (
        text for split, text in labeled_documents(val_limit=0, sources=sources)
        if split == "train"
    )
    return list(limited_documents(
        documents, TOKENIZER_CONFIG.max_chars, TOKENIZER_CONFIG.doc_cap
    ))


# 2. 从 Val 中取少量文档，仅用于编解码验证，不传入训练入口。
def get_validation_texts(sources):
    return [
        text for split, text in labeled_documents(
            train_limit=0, val_limit=VAL_LIMIT, sources=sources
        ) if split == "val"
    ]


# 3. 验证普通词表与 Merge Rules 的对应关系。
def check_vocabulary(tokenizer):
    vocab = tokenizer.vocab
    merges = tokenizer.merges
    specials = tokenizer.special_token_to_id
    return (
        set(vocab) == set(range(len(vocab)))
        and all(vocab.get(i) == bytes([i]) for i in range(256))
        and 0 < len(merges)
        and len(vocab) == 256 + len(merges) + len(specials)
        and len(vocab) <= TOKENIZER_CONFIG.vocab_size
        and list(merges.values()) == list(range(256, 256 + len(merges)))
        and all(a < new_id and b < new_id
                and vocab[new_id] == vocab[a] + vocab[b]
                for (a, b), new_id in merges.items())
    )


def check_special_tokens(tokenizer):
    specials = tokenizer.special_token_to_id
    first_id = len(tokenizer.vocab) - len(SPECIAL_TOKENS)
    return (
        specials == dict(zip(SPECIAL_TOKENS, range(first_id, len(tokenizer.vocab))))
        and all(
            tokenizer.vocab[token_id] == token.encode("utf-8")
            and tokenizer.encode_special(token) == token_id
            and tokenizer.encode(token, allow_special=True) == [token_id]
            and token_id not in tokenizer.encode_ordinary(token)
            and tokenizer.decode([token_id]) == token
            for token, token_id in specials.items()
        )
    )


# 4. 完成真实语料训练、产物加载、编解码及重复训练验证。
def main():
    start = perf_counter()
    print("=== Step01 - Tokenizer Functional Verification ===")
    print(f"Source: {SOURCE_CONFIG.train_source}")
    print(f"Seed: {SOURCE_CONFIG.seed}")
    print(f"Configured val_ratio: {SOURCE_CONFIG.val_ratio:.2%}")
    print(f"Max training characters: {TOKENIZER_CONFIG.max_chars:,}")
    print(f"Document character cap: {TOKENIZER_CONFIG.doc_cap:,}")
    print(f"Target vocabulary size: {TOKENIZER_CONFIG.vocab_size:,}")

    sources = resolve_sources(SOURCE_CONFIG)
    for path in sources.train_files:
        print(f"Source file: {path}")

    train_texts = get_training_texts(sources)
    val_texts = get_validation_texts(sources)
    train_chars = sum(map(len, train_texts))
    print(f"Training documents used: {len(train_texts):,}")
    print(f"Training characters used: {train_chars:,}")
    print(f"Validation documents sampled: {len(val_texts):,}")

    if not train_texts or not val_texts:
        print("[FAIL] Training and validation texts must both be non-empty.")
        print("Functional Verification: FAILED")
        return 1

    print("\nTraining tokenizer...", flush=True)
    train_start = perf_counter()
    trained = train_tokenizer(TOKENIZER_CONFIG, train_texts, OUTPUT_PATH)
    train_elapsed = perf_counter() - train_start
    loaded = ByteLevelBPETokenizer.load(OUTPUT_PATH)
    file_fingerprint = hashlib.sha256(OUTPUT_PATH.read_bytes()).hexdigest()

    # 真实 Val 文档用于统计；额外样例覆盖 Unicode、空文本和特殊 Token 字面量。
    examples = val_texts + ["Hello, world!", "中文分词测试 😊\n", "", "<|bos|>"]
    single_ids = [loaded.encode(text) for text in examples]
    batch_ids = loaded.encode_batch(examples)
    bos = loaded.encode_special("<|bos|>")
    end = loaded.encode_special("<|assistant_end|>")
    wrapped = loaded.encode_batch(examples, prepend="<|bos|>", append="<|assistant_end|>")

    # 压缩统计只使用真实 Val 文档，不加入人工样例或特殊 Token。
    val_bytes = sum(len(text.encode("utf-8")) for text in val_texts)
    val_tokens = sum(len(ids) for ids in single_ids[:len(val_texts)])

    print("\n=== Tokenizer Statistics ===")
    print(f"Vocabulary size: {len(loaded.vocab):,}")
    print(f"Merge rules: {len(loaded.merges):,}")
    print(f"Special tokens: {len(loaded.special_token_to_id):,}")
    print(f"Tokenizer file: {OUTPUT_PATH.resolve()}")
    print(f"Tokenizer file size: {OUTPUT_PATH.stat().st_size:,} bytes")
    print(f"Tokenizer SHA-256: {file_fingerprint}")
    print(f"Training elapsed: {train_elapsed:.2f}s")
    print(f"Validation UTF-8 bytes: {val_bytes:,}")
    print(f"Validation tokens: {val_tokens:,}")
    if val_tokens:
        print(f"Validation bytes per token: {val_bytes / val_tokens:.4f}")

    # 记录实际小批量编码速度，仅供观察，不作为性能验收门槛。
    encode_start = perf_counter()
    encoded_val = loaded.encode_batch(val_texts)
    encode_elapsed = perf_counter() - encode_start
    if encode_elapsed > 0:
        print(f"Validation batch encoding: {val_tokens / encode_elapsed:,.0f} tokens/s")

    # 重新从相同数据源读取训练文本，再训练一次。重复产物仅存于临时目录。
    print("\nRepeating training with the same source and config...", flush=True)
    repeated_texts = get_training_texts(resolve_sources(SOURCE_CONFIG))
    with TemporaryDirectory() as temp_dir:
        repeated_path = Path(temp_dir) / "tokenizer.json"
        repeated = train_tokenizer(TOKENIZER_CONFIG, repeated_texts, repeated_path)
        repeated_fingerprint = hashlib.sha256(repeated_path.read_bytes()).hexdigest()

    checks = {
        "Training and validation texts are non-empty": bool(train_texts and val_texts),
        "Training character limits are respected": (
            0 < train_chars <= TOKENIZER_CONFIG.max_chars
            and all(0 < len(text) <= TOKENIZER_CONFIG.doc_cap for text in train_texts)
        ),
        "Vocabulary and merge rules are consistent": check_vocabulary(loaded),
        "Save/load preserves tokenizer tables and encoding": (
            trained.vocab == loaded.vocab
            and list(trained.merges.items()) == list(loaded.merges.items())
            and trained.special_token_to_id == loaded.special_token_to_id
            and trained.pat_str == loaded.pat_str
            and trained.encode_batch(examples) == single_ids
        ),
        "Ordinary encoding round-trip": all(
            loaded.decode(ids) == text for text, ids in zip(examples, single_ids)
        ),
        "Batch encoding equals single encoding": (
            batch_ids == single_ids and encoded_val == single_ids[:len(val_texts)]
        ),
        "Special tokens are consistent": check_special_tokens(loaded),
        "Special token prepend/append is correct": (
            wrapped == [[bos] + ids + [end] for ids in single_ids]
        ),
        "Loaded fingerprint matches saved file": loaded.fingerprint == file_fingerprint,
        "Repeated source provides identical training texts": train_texts == repeated_texts,
        "Repeated training produces identical tokenizer": (
            loaded.vocab == repeated.vocab
            and list(loaded.merges.items()) == list(repeated.merges.items())
            and loaded.special_token_to_id == repeated.special_token_to_id
            and file_fingerprint == repeated_fingerprint
        ),
    }

    print("\n=== Verification Results ===")
    for name, passed in checks.items():
        print(f"[{'PASS' if passed else 'FAIL'}] {name}")
    print(f"Checks: {sum(checks.values())}/{len(checks)} passed")
    print(f"Elapsed: {perf_counter() - start:.2f}s")
    print(f"Functional Verification: {'PASSED' if all(checks.values()) else 'FAILED'}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
