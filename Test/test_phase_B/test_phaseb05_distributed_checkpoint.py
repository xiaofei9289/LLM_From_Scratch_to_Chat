"""B06.4 CPU 功能验收；真实 CUDA/NCCL 留到云端。"""
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from Step03_model.model00_configure.model00_config import BaseModelConfig
from Step03_model.model03_GPT_model.gpt_model import GPT
from Step04_training_pipeline.pipeline01_configure import TrainingConfig
from Step04_training_pipeline.pipeline03_optimizer import build_optimizers
from Step04_training_pipeline.pipeline05_checkpoint import save_checkpoint, load_checkpoint, capture_rng_state

ROOT = Path(__file__).resolve().parents[2]


def test_topology_mismatch(tmp_path):
    config = TrainingConfig(tokenizer_path=None)
    model = GPT(BaseModelConfig(vocab_size=32, context_length=8, d_model=32,
                               n_layers=1, n_heads=4, n_kv_heads=2, d_ff=64))
    optimizers = build_optimizers(model, config)
    topology = {"strategy": "ddp", "dp_size": 2, "tp_size": 1, "pp_size": 1, "device_type": "cpu"}
    path = tmp_path / "ddp.pt"
    save_checkpoint(path, model, optimizers, 0, config,
                    parallel_topology=topology, rank_rng_states=[capture_rng_state(torch.device("cpu")) for _ in range(2)])
    for wrong in (None, dict(topology, dp_size=4), dict(topology, device_type="cuda")):
        with pytest.raises(ValueError, match="并行拓扑"):
            load_checkpoint(path, model, optimizers, config, parallel_topology=wrong)
    single = tmp_path / "single.pt"
    save_checkpoint(single, model, optimizers, 0, config)
    with pytest.raises(ValueError, match="并行拓扑"):
        load_checkpoint(single, model, optimizers, config, parallel_topology=topology)


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_resume_cpu_gloo(tmp_path, precision):
    result = subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
         "-m", "Workflows.Phase_B_Base_Model_Scaling.workflow03_verify_distributed_resume",
         "--device", "cpu", "--precision", precision, "--checkpoint", str(tmp_path / "ddp.pt")],
        cwd=ROOT, env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"),
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Distributed resume verification passed." in result.stdout


@pytest.mark.parametrize("rank", [-1, 2, True])
def test_stage04_checkpoint_rank_boundary(tmp_path, rank):
    config = TrainingConfig(tokenizer_path=None)
    model = GPT(BaseModelConfig(vocab_size=32, context_length=8, d_model=32,
                               n_layers=1, n_heads=4, n_kv_heads=2, d_ff=64))
    optimizers = build_optimizers(model, config)
    topology = {"strategy": "ddp", "dp_size": 2, "tp_size": 1, "pp_size": 1, "device_type": "cpu"}
    path = tmp_path / "ddp.pt"
    save_checkpoint(path, model, optimizers, 0, config,
                    parallel_topology=topology, rank_rng_states=[capture_rng_state(torch.device("cpu")) for _ in range(2)])
    with pytest.raises(ValueError, match="dp_rank"):
        load_checkpoint(path, model, optimizers, config, parallel_topology=topology, dp_rank=rank)
