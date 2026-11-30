"""Native DDP：真实 torchrun 测试与当前阶段边界。"""
import csv
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from Step04_training_pipeline.pipeline09_parallelism.parallel01_configure import ParallelConfig
from Step04_training_pipeline.pipeline09_parallelism.parallel03_data_parallel import wrap_data_parallel
from Step04_training_pipeline.pipeline09_parallelism.parallel02_runtime import ParallelRuntime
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


@pytest.mark.parametrize("kwargs", [{"gradient_as_bucket_view": 1}, {"gradient_communication": "invalid"}, {"gradient_communication": "bf16"}])
def test_unsupported_communication(kwargs):
    runtime = ParallelRuntime(ParallelConfig(), 0, torch.device("cpu"))
    with pytest.raises(ValueError):
        wrap_data_parallel(None, runtime, **kwargs)


def test_default_ddp_runtime():
    result = run_torchrun("-m", "Workflows.Phase_B_Base_Model_Scaling.workflow00_verify_ddp_runtime", "--device", "cpu")
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count("DDP_RUNTIME_PASS") == 2


def test_rank_zero_save_failure_propagates():
    code = '''
import torch
from torch.utils.data import TensorDataset
from Step02_data.data06_data_loader import build_cyclic_dataloader
from Step03_model.model00_configure.model00_config import BaseModelConfig
from Step03_model.model03_GPT_model.gpt_model import GPT
from Step04_training_pipeline.pipeline01_configure import TrainingConfig
from Step04_training_pipeline.pipeline03_optimizer import build_optimizers
from Step04_training_pipeline.pipeline07_trainer import Trainer
from Step04_training_pipeline.pipeline09_parallelism.parallel01_configure import ParallelConfig
from Step04_training_pipeline.pipeline09_parallelism.parallel02_runtime import initialize_parallel, cleanup_parallel
from Step04_training_pipeline.pipeline09_parallelism.parallel03_data_parallel import wrap_data_parallel
from unittest.mock import patch
runtime = initialize_parallel(ParallelConfig(2), "cpu")
try:
    model = GPT(BaseModelConfig(vocab_size=16, context_length=4, d_model=16, n_layers=1, n_heads=2, n_kv_heads=1, d_ff=32))
    cfg = TrainingConfig(micro_batch_size=1, max_steps=2, warmup_steps=0, tokenizer_path=None)
    x = torch.zeros(8, 4, dtype=torch.long)
    trainer = Trainer(wrap_data_parallel(model, runtime), build_cyclic_dataloader(TensorDataset(x,x), 1, rank=runtime.rank, world_size=2), None, build_optimizers(model,cfg), cfg)
    with patch("Step04_training_pipeline.pipeline07_base_trainer.save_checkpoint", side_effect=OSError("injected failure")):
        try:
            trainer.save_checkpoint("unused.pt")
        except RuntimeError as exc:
            assert "injected failure" in str(exc)
            print("SAVE_FAILURE_PROPAGATED", flush=True)
        else:
            raise AssertionError("save unexpectedly succeeded")
finally:
    cleanup_parallel()
'''
    result = run_torchrun("--no-python", sys.executable, "-c", code)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count("SAVE_FAILURE_PROPAGATED") == 2


def test_shared_rank_zero_result_and_error():
    code = '''
from Step04_training_pipeline.pipeline09_parallelism.parallel01_configure import ParallelConfig
from Step04_training_pipeline.pipeline09_parallelism.parallel02_runtime import initialize_parallel, cleanup_parallel, run_on_main
runtime = initialize_parallel(ParallelConfig(2), 'cpu')
try:
    calls = []
    def action():
        calls.append(runtime.rank)
        return {'identity': 'test'}
    assert run_on_main(action, 'test', distributed=True) == {'identity': 'test'}
    assert calls == ([0] if runtime.is_main else [])
    assert run_on_main(lambda: lambda: None, 'callback', distributed=True, return_result=False) is None
    def fail():
        raise OSError('injected')
    try:
        run_on_main(fail, 'early check', distributed=True)
    except RuntimeError as exc:
        assert 'early check failed: OSError: injected' in str(exc)
    else:
        raise AssertionError('missing broadcast failure')
    print('SHARED_RANK_ZERO_PASS', flush=True)
finally:
    cleanup_parallel()
'''
    result = run_torchrun('--no-python', sys.executable, '-c', code)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count('SHARED_RANK_ZERO_PASS') == 2


@pytest.mark.parametrize("save_checkpoints", [True, False])
def test_rank_zero_validation_loader_failure_propagates(tmp_path, save_checkpoints):
    import numpy as np

    corpus = tmp_path / "corpus"
    for split in ("train", "val"):
        with TokenBinWriter(corpus / split, dtype="uint16") as writer:
            writer.append_document([i % 32 for i in range(137)])
        build_and_save_indices(IndexedTokenCorpus(corpus / split), corpus / "indices",
                               8, prefix=split, shuffle=False)
    (corpus / "_SUCCESS").touch()
    # Real corruption: the first validation offset must be zero.
    np.array([1, 137], dtype="<u8").tofile(corpus / "val.offsets.bin")
    code = '''
import os
import sys
from Step03_model.model00_configure.model00_config import BaseModelConfig
from Step04_training_pipeline.pipeline01_configure import TrainingConfig
from Step04_training_pipeline import pipeline08_pretrain as pretrain

# Ensure no rank enters fingerprinting or model initialization after the failure.
def unexpected(*args, **kwargs):
    raise AssertionError("advanced beyond validation initialization")
pretrain.dataset_fingerprint = unexpected
pretrain.GPT = unexpected
model = BaseModelConfig(vocab_size=32, context_length=8, d_model=32,
                        n_layers=1, n_heads=4, n_kv_heads=2, d_ff=64)
training = TrainingConfig(micro_batch_size=2, max_steps=3, warmup_steps=1,
                          tokenizer_path=None, device="cpu", checkpoint_dir=sys.argv[2])
try:
    pretrain.run_pretraining(model, training, sys.argv[1],
                             save_checkpoints=sys.argv[3] == "True")
except RuntimeError as exc:
    assert str(exc) == "Validation loader initialization failed: ValueError: Offsets 起止位置与 Token 文件不一致", str(exc)
    print("VALIDATION_LOADER_FAILURE_PROPAGATED rank=" + os.environ["RANK"], flush=True)
else:
    raise AssertionError("validation loader unexpectedly succeeded")
'''
    checkpoints = tmp_path / "checkpoints"
    result = run_torchrun("--no-python", sys.executable, "-c", code,
                          str(corpus), str(checkpoints), str(save_checkpoints))
    assert result.returncode == 0, result.stdout + result.stderr
    for rank in (0, 1):
        assert result.stdout.count(f"VALIDATION_LOADER_FAILURE_PROPAGATED rank={rank}") == 1
    assert not list(checkpoints.glob("*.pt"))
    assert not (checkpoints / "training_metrics.csv").exists()
