"""真实 WikiText-2 端到端验收：重新训练 Tokenizer、准备数据、预训练并生成。"""

import argparse
import csv
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch

from Step00_corpus.corpus00_config import SourceConfig
from Step00_corpus.corpus01_sources import resolve_sources, labeled_documents
from Step01_tokenizer.tokenizer00_config import TokenizerConfig
from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
from Step01_tokenizer.tokenizer04_train_tokenizer import train_tokenizer
from Step02_data.data00_config import DataConfig
from Step02_data.data07_prepare_dataset import prepare_dataset
from Step03_model.model00_configure.model00_config import BaseModelConfig
from Step03_model.model03_GPT_model.gpt_model import GPT
from Step04_training_pipeline.pipeline01_configure import TrainingConfig
from Step04_training_pipeline.pipeline05_checkpoint import dataset_fingerprint, tokenizer_fingerprint
from Step04_training_pipeline.pipeline06_evaluator import evaluate
from Step04_training_pipeline.pipeline08_pretrain import (
    build_dataloaders, get_device, run_pretraining, set_seed,
)
from Step05_inference_pipeline.inference00_config import InferenceConfig
from Step05_inference_pipeline.inference04_engine import InferenceEngine

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ("https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/"
          "wikitext-2-raw-v1/train-00000-of-00001.parquet")
SEED = 42
TRAIN_LIMIT = 1000
VAL_LIMIT = 100
MAX_STEPS = 200
INTERVAL = 50
PROMPTS = ("Once upon a time", "The history of the city", "The earth is")


def check(name, ok, passed):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    if not ok:
        raise ValueError(f"Verification failed: {name}")
    passed.append(name)


def verify(device_name, version):
    start = perf_counter()
    passed = []
    device = get_device(device_name)
    output = ROOT / "outputs/verification/end_to_end" / f"v{version:03d}"
    # 独立版本，绝不覆盖此前的验收产物；失败也保留现场。
    output.mkdir(parents=True, exist_ok=False)
    tokenizer_path = output / "tokenizer.json"
    corpus_dir = output / "dataset"
    checkpoint_dir = output / "checkpoints"
    print("=== Real Corpus End-to-End Verification ===")
    print(f"Output: {output}\nDevice: {device} | PyTorch: {torch.__version__}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")

    # 1. Step00：允许复用原始语料缓存，但不使用已生成的 Tokenizer 或 Dataset。
    print("\n--- Step00: Corpus ---")
    sources = resolve_sources(SourceConfig(
        train_source=SOURCE, val_source=None, use_manifest=False,
        download_dir=ROOT / "datasets/verification/step00/downloads",
        val_ratio=0.1, seed=SEED,
    ))
    source_path = sources.train_files[0]
    source_hash = tokenizer_fingerprint(source_path)  # 通用文件 SHA-256
    counts = {"train": 0, "val": 0}
    doc_hashes = {"train": set(), "val": set()}
    for split, text in labeled_documents(TRAIN_LIMIT, VAL_LIMIT, sources=sources):
        counts[split] += 1
        doc_hashes[split].add(hashlib.sha256(text.encode("utf-8")).hexdigest())
    check("Real corpus resolved; selected train/val counts and disjoint texts",
          counts == {"train": TRAIN_LIMIT, "val": VAL_LIMIT}
          and not (doc_hashes["train"] & doc_hashes["val"]), passed)
    print(f"Source: {source_path}\nDocuments: {counts}")

    # 2. Step01：使用共享的划分规则，只向 BPE 训练器提供 Train 文档。
    print("\n--- Step01: Tokenizer ---")
    tokenizer_config = TokenizerConfig(max_chars=300_000, doc_cap=2_000, vocab_size=1024)
    documents = (text for split, text in labeled_documents(
        TRAIN_LIMIT, 0, sources=sources) if split == "train")
    train_tokenizer(tokenizer_config, documents, tokenizer_path)
    tokenizer = ByteLevelBPETokenizer.load(tokenizer_path)
    tokenizer_hash = tokenizer.fingerprint
    probe = "Once upon a time. 你好 🙂"
    check("Fresh tokenizer, contiguous IDs, identity and Unicode round-trip",
          len(tokenizer.vocab) == tokenizer_config.vocab_size
          and set(tokenizer.vocab) == set(range(len(tokenizer.vocab)))
          and tokenizer_hash == tokenizer_fingerprint(tokenizer_path)
          and tokenizer.decode(tokenizer.encode_ordinary(probe)) == probe, passed)

    # 3. Step02：使用刚训练完成的词表重新编码真实语料。
    print("\n--- Step02: Dataset ---")
    data_config = DataConfig(train_limit=TRAIN_LIMIT, val_limit=VAL_LIMIT,
                             context_length=128, output_dir=corpus_dir,
                             tokenizer_path=tokenizer_path)
    prepare_dataset(data_config, sources=sources)
    metadata = {split: json.loads((corpus_dir / f"{split}.meta.json").read_text(encoding="utf-8"))
                for split in counts}
    check("Fresh published dataset and both split tokenizer fingerprints",
          (corpus_dir / "_SUCCESS").is_file()
          and all(metadata[s]["num_documents"] == counts[s]
                  and metadata[s]["tokenizer_sha256"] == tokenizer_hash
                  for s in counts), passed)
    dataset_hash = dataset_fingerprint(corpus_dir, include_validation=True)

    # 4. Step03：保持已验收的小型 GPT 架构，实际词表大小由本次产物决定。
    model_config = BaseModelConfig(vocab_size=len(tokenizer.vocab), context_length=128,
                                   d_model=64, n_layers=2, n_heads=4, n_kv_heads=2,
                                   d_ff=128, mlp_type="swiglu", tie_weights=True)
    train_config = TrainingConfig(
        micro_batch_size=4, gradient_accumulation_steps=2, max_steps=MAX_STEPS,
        warmup_steps=10, learning_rate=0.003, muon_learning_rate=0.003,
        min_lr_ratio=0.1, device=str(device), seed=SEED, precision="fp32",
        eval_interval=INTERVAL, checkpoint_interval=INTERVAL,
        checkpoint_dir=str(checkpoint_dir), tokenizer_path=str(tokenizer_path), log_interval=20,
    )
    # 使用实际 DataLoader 计算完整验证集的 Batch 数，不固定历史样本数量。
    train_loader, val_loader = build_dataloaders(corpus_dir, corpus_dir / "indices",
                                                 model_config, train_config, num_workers=0)
    if val_loader is None:
        raise ValueError("Validation dataset must contain at least one sample")
    train_config.eval_batches = len(val_loader)
    x, y = next(iter(train_loader))
    check("Training batch shape, token range and next-token shift",
          x.shape == y.shape == (4, 128) and x.dtype == y.dtype == torch.long
          and int(min(x.min(), y.min())) >= 0
          and int(max(x.max(), y.max())) < model_config.vocab_size
          and torch.equal(x[:, 1:], y[:, :-1]), passed)
    sample_counts = {"train": len(train_loader.dataset), "val": len(val_loader.dataset)}
    print(f"Samples: {sample_counts}")

    # 5. Step04：先获得随机初始化的基准，再调用真正的预训练入口。
    print("\n--- Step03/04: Model and Pretraining ---")
    set_seed(SEED)
    model = GPT(model_config).to(device)
    initial_weights = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
    baseline = evaluate(model, val_loader, device)
    check("Initial validation metrics finite", all(math.isfinite(v) for v in baseline.values()), passed)
    print(f"Step 0 | Val Loss: {baseline['val_loss']:.6f} | PPL: {baseline['perplexity']:.6f}")
    del model, train_loader
    run_pretraining(model_config, train_config, corpus_dir, num_workers=0)

    # 6. 重新读取磁盘产物，独立确认身份、训练状态和验证指标。
    steps = list(range(INTERVAL, MAX_STEPS + 1, INTERVAL))
    paths = [checkpoint_dir / f"checkpoint_step_{step}.pt" for step in steps]
    check("All four checkpoints published without temporary files",
          set(checkpoint_dir.glob("*.pt")) == set(paths)
          and not list(checkpoint_dir.glob("*.tmp")), passed)
    history = [{"step": 0, **baseline}]
    identity_ok = True
    model = GPT(model_config).to(device)
    for step, path in zip(steps, paths):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        identity_ok &= (checkpoint["global_step"] == step
                        and checkpoint["model_config"] == asdict(model_config)
                        and checkpoint["training_config"] == asdict(train_config)
                        and checkpoint["tokenizer_sha256"] == tokenizer_hash
                        and checkpoint["dataset_sha256"] == dataset_hash
                        and checkpoint["data_schedule"] == "infinite_cyclic_v1"
                        and set(checkpoint["optimizers"]) == {"muon", "adamw"}
                        and all(opt["state"] for opt in checkpoint["optimizers"].values())
                        and set(checkpoint["rng_state"]) == {"python", "numpy", "torch", "cuda"}
                        and all(torch.isfinite(t).all().item() for t in checkpoint["model"].values()))
        model.load_state_dict(checkpoint["model"], strict=True)
        metrics = evaluate(model, val_loader, device)
        history.append({"step": step, **metrics})
        print(f"Reloaded step {step} | Val Loss: {metrics['val_loss']:.6f} | PPL: {metrics['perplexity']:.6f}")
    check("Checkpoint configuration, identities and training states",
          identity_ok and any(not torch.equal(p.detach().cpu(), initial_weights[n])
                              for n, p in model.named_parameters()), passed)
    check("Full validation metrics finite and final loss lower than initial",
          all(math.isfinite(row[k]) for row in history for k in ("val_loss", "perplexity"))
          and history[-1]["val_loss"] < baseline["val_loss"], passed)
    del model, val_loader

    # 7. Step05：只交给实际 InferenceEngine 本次的 Tokenizer 和最终 Checkpoint。
    print("\n--- Step05: Inference ---")
    final_path = paths[-1]
    checkpoint_hashes = {p.name: tokenizer_fingerprint(p) for p in paths}
    engine = InferenceEngine(InferenceConfig(
        checkpoint_path=str(final_path), tokenizer_path=str(tokenizer_path),
        device=str(device), max_new_tokens=32, greedy=True, seed=SEED,
        stop_at_eos=False, use_kv_cache=True,
    ))
    check("Inference loader restores exact final weights and configuration",
          engine.checkpoint_step == MAX_STEPS and engine.model.config == model_config
          and not engine.model.training and engine.tokenizer.fingerprint == tokenizer_hash
          and all(torch.equal(t.detach().cpu(), checkpoint["model"][n])
                  for n, t in engine.model.state_dict().items()), passed)
    rows = []
    greedy_ok = True
    sampled_ok = True
    for prompt in PROMPTS:
        text = engine.generate(prompt, include_prompt=False)
        stream = "".join(engine.stream(prompt, include_prompt=False))
        batch = engine.generate_batch(prompt, num_samples=3, include_prompt=False)
        no_cache = engine.generate(prompt, include_prompt=False, use_kv_cache=False)
        greedy_ok &= bool(text) and text == stream == no_cache and batch == [text] * 3
        options = dict(greedy=False, temperature=0.8, top_k=20, seed=SEED, include_prompt=False)
        sampled = engine.generate(prompt, **options)
        sampled_ok &= bool(sampled) and sampled == engine.generate(prompt, **options)
        sampled_ok &= sampled == "".join(engine.stream(prompt, **options))
        rows.extend([{"prompt": prompt, "sampling": "greedy", "continuation": text},
                     {"prompt": prompt, "sampling": "topk20_seed42", "continuation": sampled}])
        print(f"Prompt: {prompt!r}\nGreedy: {text!r}\nTop-K: {sampled!r}")
    check("Greedy generation, streaming, batch and no-cache agree", greedy_ok, passed)
    check("Fixed-seed Top-K generation and streaming agree", sampled_ok, passed)
    check("Raw source, new tokenizer, dataset and checkpoint identities unchanged",
          tokenizer_fingerprint(source_path) == source_hash
          and tokenizer_fingerprint(tokenizer_path) == tokenizer_hash
          and dataset_fingerprint(corpus_dir, include_validation=True) == dataset_hash
          and all(tokenizer_fingerprint(p) == checkpoint_hashes[p.name] for p in paths), passed)

    # 8. 输出可审计报告；只有全部通过才生成最终验收报告。
    with (output / "validation.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["step", "val_loss", "perplexity"])
        writer.writeheader()
        writer.writerows(history)
    with (output / "generation.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["prompt", "sampling", "continuation"])
        writer.writeheader()
        writer.writerows(rows)
    report = dict(status="PASSED", checks=passed, source=SOURCE, source_sha256=source_hash,
                  tokenizer_sha256=tokenizer_hash, dataset_sha256=dataset_hash,
                  checkpoint_sha256=checkpoint_hashes, document_counts=counts,
                  sample_counts=sample_counts, model_config=asdict(model_config),
                  training_config=asdict(train_config), tokenizer_config=asdict(tokenizer_config),
                  validation=history, final_checkpoint=str(final_path),
                  torch_version=str(torch.__version__), elapsed_seconds=perf_counter()-start)
    (output / "verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nFinal checkpoint: {final_path}\nReports: {output}")
    print(f"Checks: {len(passed)}/12 passed\nElapsed: {perf_counter()-start:.2f}s")
    print("End-to-End Verification: PASSED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--version", type=int, default=1)
    args = parser.parse_args()
    if args.version <= 0:
        parser.error("--version must be positive")
    verify(args.device, args.version)
