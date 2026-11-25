"""Step01 验收：不依赖 Corpus 或 Step02。"""

from pathlib import Path
import shutil
import subprocess
import sys

from Step01_tokenizer.tokenizer00_config import TokenizerConfig
from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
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
    source = Path(__file__).resolve().parents[1] / "Step01_tokenizer"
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
