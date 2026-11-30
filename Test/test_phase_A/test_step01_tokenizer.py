"""Step01 验收：不依赖 Corpus 或 Step02。"""

import ast
from collections import Counter
import hashlib
from pathlib import Path
import random
import shutil
import subprocess
import sys

import pytest

from Step01_tokenizer.tokenizer00_config import TokenizerConfig
from Step01_tokenizer.tokenizer01_bpe_core import (
    BpeTables,
    BpeTrainingState,
    SPECIAL_TOKENS,
    SPLIT_PATTERN,
    initialize_vocab,
    pre_tokenize_text,
)
from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
from Step01_tokenizer.tokenizer03_train_bpe import (
    BpeTables as TrainBpeTables,
    train_bpe,
)
from Step01_tokenizer.tokenizer04_train_tokenizer import limited_documents, train_tokenizer


def test_document_limits():
    assert list(limited_documents(["abcdef", "ghijkl", "mnop"], 7, 4)) == ["abcd", "ghi"]


def test_train_save_load(tmp_path):
    documents = ["hello world", "hello tokenizer", "你好，世界"] * 3
    path = tmp_path / "tokenizer.json"
    tokenizer = train_tokenizer(TokenizerConfig(vocab_size=280), iter(documents), path)
    restored = ByteLevelBPETokenizer.load(path)
    assert tokenizer.merges
    assert 265 < len(tokenizer.vocab) <= 280
    assert restored.vocab == tokenizer.vocab
    assert restored.merges == tokenizer.merges
    assert restored.fingerprint is not None
    texts = ["hello world", "你好，世界 🌍", "<|bos|>"]
    batch = restored.encode_batch(texts)
    assert batch == [restored.encode_ordinary(text) for text in texts]
    assert batch == tokenizer.encode_batch(texts)
    assert [restored.decode(ids) for ids in batch] == texts
    bos = restored.encode_special("<|bos|>")
    assert restored.encode("<|bos|>", allow_special=True) == [bos]
    assert bos not in restored.encode_ordinary("<|bos|>")


def test_step01_without_other_steps(tmp_path):
    # 在隔离进程中仅放入 Step01，验证完整训练入口不依赖项目其他目录。
    source = Path(__file__).resolve().parents[2] / "Step01_tokenizer"
    shutil.copytree(source, tmp_path / "Step01_tokenizer", ignore=shutil.ignore_patterns("__pycache__"))
    code = """
import sys
sys.path.insert(0, sys.argv[1])
from pathlib import Path
from Step01_tokenizer.tokenizer00_config import TokenizerConfig
from Step01_tokenizer.tokenizer04_train_tokenizer import train_tokenizer
from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
path = Path(sys.argv[1]) / 'tokenizer.json'
train_tokenizer(TokenizerConfig(vocab_size=280), ['hello world', '你好'], path)
tokenizer = ByteLevelBPETokenizer.load(path)
assert tokenizer.decode(tokenizer.encode_ordinary('hello 你好')) == 'hello 你好'
assert not any(name.startswith(('Step00_corpus', 'Step02_data')) for name in sys.modules)
"""
    subprocess.run([sys.executable, "-I", "-c", code, str(tmp_path)], check=True, cwd=tmp_path)


# ===== 2. BPE 基础工具与训练算法 =====
def test_initialize_vocab():
    vocab = initialize_vocab()
    assert list(vocab) == list(range(256))
    assert list(vocab.values()) == [bytes([i]) for i in range(256)]


def test_pre_tokenization():
    # 重复词、前导空格、数字两位切分、中文 UTF-8 字节。
    text = "hello hello hello 12345\n你好 你好"
    expected = ["hello", " hello", " hello", " ", "12", "34", "5", "\n", "你好", " 你好"]
    assert SPLIT_PATTERN.findall(text) == expected
    assert pre_tokenize_text(text) == Counter(piece.encode("utf-8") for piece in expected)
    assert pre_tokenize_text("") == Counter()


def test_tokenizer_does_not_depend_on_training_flow():
    source = Path(__file__).resolve().parents[2] / "Step01_tokenizer" / "tokenizer02_tokenizer.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    imports = [node for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    assert any(node.level == 1 and node.module == "tokenizer01_bpe_core" for node in imports)
    assert not any(node.level == 1 and node.module == "tokenizer03_train_bpe" for node in imports)


def test_bpe_core_owns_training_state_and_tables():
    # 训练状态与训练结果属于 BPE 核心；旧训练模块导入路径仍兼容。
    assert TrainBpeTables is BpeTables
    state = BpeTrainingState(Counter({b"ab": 1, b"abc": 2}))
    assert state.pop_best_pair() == (97, 98)
    state.merge_pair((97, 98), 256)
    assert state.pop_best_pair() == (256, 99)
    state.merge_pair((256, 99), 257)
    assert state.pop_best_pair() is None


def test_bpe_state_min_frequency():
    state = BpeTrainingState(Counter({b"ab": 1}))
    assert state.pop_best_pair(min_frequency=2) is None
    assert state.pop_best_pair(min_frequency=1) == (97, 98)



def test_bpe_training():
    # ab 出现 3 次；合并后 (ab, c) 出现 2 次。
    tables = train_bpe(["ab", "abc", "abc"], vocab_size=258, special_tokens=[])
    assert list(tables.merges.items()) == [((97, 98), 256), ((256, 99), 257)]
    assert tables.vocab[256] == b"ab"
    assert tables.vocab[257] == b"abc"
    assert tables.vocab_size == 258

    # 不允许跨 Pre-token 边界或跨文档合并。
    tables = train_bpe(["a!", "b", "c"], vocab_size=260, special_tokens=[])
    assert tables.merges == {}


def test_bpe_tie_breaking():
    # ab 和 cd 同频，当前实现选择字典序较小的 Token ID Pair。
    for documents in (["cd", "ab"], ["ab", "cd"]):
        tables = train_bpe(documents, vocab_size=257, special_tokens=[])
        assert tables.merges == {(97, 98): 256}
        assert tables.vocab[256] == b"ab"


def reference_bpe(documents, vocab_size, min_frequency=1):
    """朴素参考实现：每轮重新扫描全部 Pre-token，独立计算 Pair 和合并。"""
    vocab = {i: bytes([i]) for i in range(256)}
    merges = {}
    # 共享 Regex 规则，但不复用生产代码的词频、Pair 统计或合并函数。
    words = [list(piece.encode("utf-8"))
             for text in documents for piece in SPLIT_PATTERN.findall(text)]

    while len(vocab) < vocab_size - len(SPECIAL_TOKENS):
        counts = Counter()
        for word in words:
            counts.update(zip(word, word[1:]))
        if not counts:
            break

        pair = min(counts, key=lambda p: (-counts[p], p))
        if counts[pair] < min_frequency:
            break

        new_id = len(vocab)
        vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]
        merges[pair] = new_id

        # 逐个 Pre-token 执行从左向右的非重叠合并。
        for index, word in enumerate(words):
            merged = []
            i = 0
            while i < len(word):
                if tuple(word[i:i + 2]) == pair:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            words[index] = merged

    specials = {}
    for token in SPECIAL_TOKENS:
        token_id = len(vocab)
        specials[token] = token_id
        vocab[token_id] = token.encode("utf-8")
    return vocab, merges, specials


def test_bpe_reference_consistency():
    # 固定随机种子；覆盖重复 Pair、重叠合并、同频、多文档与 Unicode。
    rng = random.Random(42)
    corpora = [
        [],
        ["aaaaa", "aaaa", "abababa", "abababa", "abcabc"],
        ["hello hello", "hello world", "你好，世界 🌍", "123456\n"] * 3,
    ]
    for _ in range(12):
        corpora.append([
            "".join(rng.choice("aabc你好12 !") for _ in range(rng.randint(1, 24)))
            for _ in range(8)
        ])

    for documents in corpora:
        for vocab_size in (265, 275, 300):
            for min_frequency in (1, 2):
                vocab, merges, specials = reference_bpe(documents, vocab_size, min_frequency)
                tables = train_bpe(iter(documents), vocab_size=vocab_size,
                                   min_frequency=min_frequency)
                context = (documents, vocab_size, min_frequency)
                assert tables.vocab == vocab, context
                # dict 相等不比较插入顺序，因此额外检查 Merge 的实际顺序。
                assert list(tables.merges.items()) == list(merges.items()), context
                assert tables.special_token_to_id == specials, context


def test_vocab_size_and_min_frequency():
    # 目标词表包含 Special Tokens；词频不足或无 Pair 时允许提前停止。
    base = 256 + len(SPECIAL_TOKENS)
    tables = train_bpe(["abc"] * 3, vocab_size=base)
    assert tables.vocab_size == base
    assert tables.merges == {}
    assert tables.num_mergeable_tokens == 256

    tables = train_bpe(["abc"] * 3, vocab_size=base + 1)
    assert tables.vocab_size == base + 1
    assert len(tables.merges) == 1
    assert list(tables.special_token_to_id.values()) == list(range(257, base + 1))

    tables = train_bpe(["ab", "ab", "cd"], vocab_size=300, min_frequency=2)
    assert tables.merges == {(97, 98): 256}
    assert tables.vocab_size == base + 1
    assert train_bpe([], vocab_size=300).vocab_size == base
    with pytest.raises(ValueError, match="vocab_size"):
        train_bpe([], vocab_size=base - 1)
    with pytest.raises(ValueError, match="min_frequency"):
        train_bpe([], min_frequency=0)


# ===== 3. 编解码、特殊 Token 与产物身份 =====
def test_unicode_roundtrip():
    tokenizer = ByteLevelBPETokenizer(train_bpe(["hello 你好 🌍"] * 3, vocab_size=280))
    for text in ("", "hello world", "你好，世界", "🌍🙂", "a\n\r\t  b", "é e\u0301", "\x00"):
        ids = tokenizer.encode_ordinary(text)
        assert tokenizer.decode(ids) == text
        # 单个 Token 可能只是 UTF-8 的一部分，拼接字节后才是完整文本。
        assert b"".join(tokenizer.decode_single_token_bytes(i) for i in ids) == text.encode("utf-8")


def test_special_tokens_and_batch():
    tokenizer = ByteLevelBPETokenizer(train_bpe(["hello 你好"] * 3, vocab_size=280))
    for token in SPECIAL_TOKENS:
        token_id = tokenizer.encode_special(token)
        assert tokenizer.encode(token, allow_special=True) == [token_id]
        assert tokenizer.decode([token_id]) == token
        assert token_id not in tokenizer.encode_ordinary(token)

    texts = ["hello", "你好", "", "<|bos|>hello<|user_end|>"]
    bos = tokenizer.encode_special("<|bos|>")
    end = tokenizer.encode_special("<|assistant_end|>")
    for allow_special in (False, True):
        batch = tokenizer.encode_batch(texts, prepend="<|bos|>", append="<|assistant_end|>",
                                       num_threads=2, allow_special=allow_special)
        expected = [tokenizer.encode(text, prepend="<|bos|>", append="<|assistant_end|>",
                                     allow_special=allow_special) for text in texts]
        assert batch == expected
        assert all(ids[0] == bos and ids[-1] == end for ids in batch)
        assert batch[2] == [bos, end]
        assert [tokenizer.decode(ids[1:-1]) for ids in batch] == texts
    assert tokenizer.encode_batch([]) == []


def test_tokenizer_fingerprint(tmp_path):
    tokenizer = ByteLevelBPETokenizer(train_bpe(["hello"] * 3, vocab_size=280))
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    first = ByteLevelBPETokenizer.load(path)
    assert first.fingerprint == hashlib.sha256(path.read_bytes()).hexdigest()
    assert ByteLevelBPETokenizer.load(path).fingerprint == first.fingerprint

    # JSON 末尾追加换行，词表不变但文件字节发生变化。
    path.write_bytes(path.read_bytes() + b"\n")
    second = ByteLevelBPETokenizer.load(path)
    assert second.vocab == first.vocab
    assert second.merges == first.merges
    assert second.fingerprint == hashlib.sha256(path.read_bytes()).hexdigest()
    assert second.fingerprint != first.fingerprint


@pytest.mark.parametrize('threads', [1, 2, 8])
def test_native_batch_decode(tmp_path, threads):
    tokenizer = ByteLevelBPETokenizer(train_bpe(['hello 你好🙂'] * 3, vocab_size=280))
    path = tmp_path / 'tokenizer.json'
    tokenizer.save(path)
    original = path.read_bytes()
    tokenizer = ByteLevelBPETokenizer.load(path)
    rows = [tokenizer.encode(text) for text in ('', 'hello', '你好', '🙂', 'a\n\x00')]
    # 单个非法 UTF-8 字节的 replace 语义，以及特殊 Token。
    rows += [[next(i for i, b in tokenizer.vocab.items() if b == b'\xe4')],
             [tokenizer.encode_special('<|bos|>')], []]
    assert tokenizer.decode_batch(rows, num_threads=threads) == [tokenizer.decode(row) for row in rows]
    assert tokenizer.decode_batch([], num_threads=threads) == []
    assert tokenizer.fingerprint == hashlib.sha256(original).hexdigest()
    tokenizer.save(path)
    assert path.read_bytes() == original
