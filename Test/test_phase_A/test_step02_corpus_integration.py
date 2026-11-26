"""检查 Corpus、Tokenizer 和 Step02 的接口是否正确衔接。"""

import json

from Step00_corpus.corpus00_config import SourceConfig
from Step00_corpus.corpus01_sources import labeled_documents, resolve_sources
from Step01_tokenizer.tokenizer00_config import TokenizerConfig
from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
from Step01_tokenizer.tokenizer04_train_tokenizer import train_tokenizer
from Step02_data.data00_config import DataConfig
from Step02_data.data07_prepare_dataset import prepare_dataset
from Step02_data.data03_indexed_corpus import IndexedTokenCorpus
from Step02_data.data05_get_dataset import GPTDataset


def test_prepare_dataset(tmp_path):
    train_texts = ["hello world " * 20, "你好，世界 " * 20]
    val_text = "validation text " * 20
    train_file = tmp_path / "train.txt"
    val_file = tmp_path / "val.txt"
    train_file.write_text("<|endoftext|>".join(train_texts), encoding="utf-8")
    val_file.write_text(val_text, encoding="utf-8")
    sources = resolve_sources(SourceConfig(
        train_source=train_file, val_source=val_file, use_manifest=False,
    ))
    tokenizer_path = tmp_path / "custom" / "tokenizer.json"
    documents = (text for _, text in labeled_documents(val_limit=0, sources=sources))
    train_tokenizer(TokenizerConfig(vocab_size=280), documents, tokenizer_path)
    tokenizer = ByteLevelBPETokenizer.load(tokenizer_path)
    output_dir = tmp_path / "data" / "v001"
    prepare_dataset(DataConfig(
        context_length=8, output_dir=output_dir, tokenizer_path=tokenizer_path,
    ), sources=sources)
    assert (output_dir / "_SUCCESS").is_file()
    bos = tokenizer.encode_special("<|bos|>")
    for split, texts in [("train", train_texts), ("val", [val_text])]:
        corpus = IndexedTokenCorpus(output_dir / split)
        assert corpus.num_documents == len(texts)
        for i, text in enumerate(texts):
            assert corpus.get_document(i).tolist() == [bos] + tokenizer.encode_ordinary(text)
        meta = json.loads((output_dir / f"{split}.meta.json").read_text())
        assert meta["tokenizer_sha256"] == tokenizer.fingerprint
        dataset = GPTDataset(corpus, output_dir / "indices", 8, prefix=split)
        x, y = dataset[0]
        assert x.shape == y.shape == (8,)
        assert x[1:].tolist() == y[:-1].tolist()
