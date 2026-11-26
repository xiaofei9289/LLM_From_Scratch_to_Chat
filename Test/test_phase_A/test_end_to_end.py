"""完整流程验收：本地微型文本 -> Tokenizer -> Dataset -> GPT -> 生成。"""

import json

import torch

from Step00_corpus.corpus00_config import SourceConfig
from Step00_corpus.corpus01_sources import labeled_documents, resolve_sources
from Step01_tokenizer.tokenizer00_config import TokenizerConfig
from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
from Step01_tokenizer.tokenizer04_train_tokenizer import train_tokenizer
from Step02_data.data00_config import DataConfig
from Step02_data.data07_prepare_dataset import prepare_dataset
from Step03_model.model00_configure.model00_config import BaseModelConfig
from Step04_training_pipeline.pipeline01_configure import TrainingConfig
from Step04_training_pipeline.pipeline05_checkpoint import dataset_fingerprint
from Step04_training_pipeline.pipeline08_pretrain import run_pretraining
from Step05_inference_pipeline.inference00_config import InferenceConfig
from Step05_inference_pipeline.inference04_engine import InferenceEngine


def test_end_to_end(tmp_path):
    # 1. Corpus：人工小语料，明确区分训练集与验证集，不需要下载。
    train_file = tmp_path / "train.txt"
    val_file = tmp_path / "val.txt"
    train_file.write_text("hello world 你好 " * 30 + "<|endoftext|>" + "hello GPT " * 30, encoding="utf-8")
    val_file.write_text("hello validation 你好 " * 20, encoding="utf-8")
    sources = resolve_sources(SourceConfig(
        train_source=train_file, val_source=val_file, use_manifest=False,
    ))

    # 2. Tokenizer：只使用训练文本，保存并重新加载实际词表。
    tokenizer_path = tmp_path / "tokenizer.json"
    documents = (text for _, text in labeled_documents(val_limit=0, sources=sources))
    train_tokenizer(TokenizerConfig(vocab_size=280), documents, tokenizer_path)
    tokenizer = ByteLevelBPETokenizer.load(tokenizer_path)
    assert tokenizer.decode(tokenizer.encode_ordinary("hello 你好")) == "hello 你好"

    # 3. Data：生成实际二进制语料、索引及完成标记。
    corpus_dir = tmp_path / "data" / "v001"
    prepare_dataset(DataConfig(
        context_length=8, output_dir=corpus_dir, tokenizer_path=tokenizer_path,
    ), sources=sources)
    assert (corpus_dir / "_SUCCESS").is_file()
    for split in ("train", "val"):
        meta = json.loads((corpus_dir / f"{split}.meta.json").read_text())
        assert meta["tokenizer_sha256"] == tokenizer.fingerprint
        assert (corpus_dir / "indices" / f"{split}_sample_idx.npy").is_file()

    # 4. Training：使用真正的预训练入口，训练 2 步并保存 Checkpoint。
    checkpoint_dir = tmp_path / "checkpoints"
    model_config = BaseModelConfig(
        vocab_size=len(tokenizer.vocab), context_length=8, d_model=32,
        n_layers=1, n_heads=4, n_kv_heads=2, d_ff=64,
    )
    train_config = TrainingConfig(
        micro_batch_size=2, gradient_accumulation_steps=1, max_steps=2,
        warmup_steps=1, device="cpu", eval_interval=2, eval_batches=1,
        checkpoint_interval=2, checkpoint_dir=str(checkpoint_dir),
        tokenizer_path=str(tokenizer_path),
    )
    run_pretraining(model_config, train_config, corpus_dir)
    path = checkpoint_dir / "checkpoint_step_2.pt"
    assert path.is_file()
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    assert checkpoint["global_step"] == 2
    assert checkpoint["tokenizer_sha256"] == tokenizer.fingerprint
    assert checkpoint["dataset_sha256"] == dataset_fingerprint(corpus_dir, include_validation=True)

    # 5. Inference：自动恢复真实模型配置，验证文本、流式与同 Prompt 批量输出。
    engine = InferenceEngine(InferenceConfig(
        checkpoint_path=str(path), tokenizer_path=str(tokenizer_path),
        device="cpu", greedy=True, max_new_tokens=4,
    ))
    assert engine.checkpoint_step == 2
    assert engine.model.config == model_config
    assert not engine.model.training
    prompt = "hello 你好"
    text = engine.generate(prompt, include_prompt=True)
    assert isinstance(text, str) and text.startswith(prompt)
    assert "".join(engine.stream(prompt, include_prompt=True)) == text
    assert engine.generate_batch(prompt, num_samples=3) == [text] * 3
    assert engine.generate(prompt, use_kv_cache=False) == text
