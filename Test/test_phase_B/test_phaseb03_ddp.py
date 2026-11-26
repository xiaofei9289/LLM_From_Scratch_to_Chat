"""Native DDP：真实 torchrun 测试与当前阶段边界。"""
import csv
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from Step04_training_pipeline.pipeline09_parallelism.parallel01_configure import ParallelConfig
from Step04_training_pipeline.pipeline09_parallelism.parallel03_data_parallel import require_ddp
from Step04_training_pipeline.pipeline08_pretrain import run_pretraining
from Step04_training_pipeline.pipeline01_configure import TrainingConfig
from Step03_model.model00_configure.model00_config import BaseModelConfig
from Step02_data.data02_binary_writer import TokenBinWriter
from Step02_data.data03_indexed_corpus import IndexedTokenCorpus
from Step02_data.data04_index_builder import build_and_save_indices

from Workflows.Phase_B_Base_Model_Scaling.workflow03_verify_distributed_resume import assert_state_close

ROOT = Path(__file__).resolve().parents[2]


def run_torchrun(*args):
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--standalone",
         "--nproc-per-node=2", *args],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=120,
    )


@pytest.mark.parametrize("precision,bucket_view", [("fp32", False), ("bf16", True)])
def test_native_ddp(precision, bucket_view):
    options = ["--bucket-view"] if bucket_view else []
    result = run_torchrun("-m", "Workflows.Phase_B_Base_Model_Scaling.workflow01_verify_ddp",
                          "--device", "cpu", "--precision", precision, *options)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "DDP verification passed." in result.stdout
    assert "Distributed optimizer semantics verification passed." in result.stdout


def test_ddp_pretraining_entry(tmp_path):
    # 真实 Memmap、Index、GPTDataset；不依赖下载语料。
    corpus = tmp_path / "corpus"
    for split in ("train", "val"):
        with TokenBinWriter(corpus / split, dtype="uint16") as writer:
            writer.append_document([i % 32 for i in range(137)])
        build_and_save_indices(IndexedTokenCorpus(corpus / split), corpus / "indices",
                               8, prefix=split, shuffle=False)
    (corpus / "_SUCCESS").touch()
    code = '''
from Step03_model.model00_configure.model00_config import BaseModelConfig
from Step04_training_pipeline.pipeline01_configure import TrainingConfig
from Step04_training_pipeline.pipeline08_pretrain import run_pretraining
import sys
model = BaseModelConfig(vocab_size=32, context_length=8, d_model=32,
                        n_layers=1, n_heads=4, n_kv_heads=2, d_ff=64)
training = TrainingConfig(micro_batch_size=2, gradient_accumulation_steps=2,
                          max_steps=3, warmup_steps=1, tokenizer_path=None,
                          device="cpu", eval_interval=1, eval_batches=2,
                          log_interval=1, checkpoint_interval=1, checkpoint_dir=sys.argv[2])
run_pretraining(model, training, sys.argv[1],
                resume_path=sys.argv[3] if len(sys.argv) > 3 else None)
'''
    result = run_torchrun("--no-python", sys.executable, "-c", code,
                          str(corpus), str(tmp_path / "checkpoints"))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "DP Size: 2" in result.stdout
    assert "Tokens per Step: 64" in result.stdout
    assert result.stdout.count("Val Loss:") == 3
    assert result.stdout.count("Training completed.") == 1
    checkpoints = tmp_path / "checkpoints"
    expected = torch.load(checkpoints / "checkpoint_step_3.pt", weights_only=True, map_location="cpu")
    assert expected["dataset_sha256"]
    with (checkpoints / "training_metrics.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [(int(r["step"]), r["event"]) for r in rows] == [
        (1,"train"), (1,"eval"), (2,"train"), (2,"eval"), (3,"train"), (3,"eval"), (3,"summary")]
    assert all(int(r["tokens_seen"]) == int(r["step"]) * 64 for r in rows)
    assert all(float(r["tokens_per_s"]) > 0 for r in rows if r["event"] == "train")
    resumed_dir = tmp_path / "resumed"
    result = run_torchrun("--no-python", sys.executable, "-c", code,
                          str(corpus), str(resumed_dir), str(checkpoints / "checkpoint_step_1.pt"))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Start Step: 1" in result.stdout
    assert result.stdout.count("Val Loss:") == 2
    actual = torch.load(resumed_dir / "checkpoint_step_3.pt", weights_only=True, map_location="cpu")
    with (resumed_dir / "training_metrics.csv").open(newline="", encoding="utf-8") as f:
        resumed_rows = list(csv.DictReader(f))
    assert [(int(r["step"]), r["event"]) for r in resumed_rows] == [
        (2,"train"), (2,"eval"), (3,"train"), (3,"eval"), (3,"summary")]
    for key in ("model", "optimizers", "rank_rng_states"):
        assert_state_close(actual[key], expected[key])


@pytest.mark.parametrize("config", [ParallelConfig(world_size=2, tp_size=2),
                                    ParallelConfig(world_size=2, pp_size=2),
                                    ParallelConfig(world_size=2, dp_strategy="fsdp2")])
def test_unsupported_backends(config):
    with pytest.raises(ValueError, match="only DDP"):
        require_ddp(config)
