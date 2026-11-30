"""B06.12：真实小型 Dataset/训练入口、预算、运行隔离和严格续训。"""
import csv
import hashlib
import json
import os
import subprocess
import sys

import pytest
import torch
import yaml

from Experiment_Settings.experiment_runner import run_experiment
from Experiment_Settings.config_loader.config_loader import resolve_training_config
from Step02_data.data02_binary_writer import TokenBinWriter
from Step02_data.data03_indexed_corpus import IndexedTokenCorpus
from Step02_data.data04_index_builder import build_and_save_indices
from Step04_training_pipeline.pipeline07_trainer import Trainer
from Workflows.Phase_B_Base_Model_Scaling.workflow03_verify_distributed_resume import assert_state_close


@pytest.fixture
def experiment(tmp_path):
    # 合成 token 序列与最小词表身份，不依赖下载或 tiktoken。
    tokenizer = tmp_path / 'tokenizer.json'
    tokenizer.write_text(json.dumps({'vocab': list(range(32))}), encoding='utf-8')
    digest = hashlib.sha256(tokenizer.read_bytes()).hexdigest()
    corpus = tmp_path / 'corpus'
    for split in ('train', 'val'):
        with TokenBinWriter(corpus / split, dtype='uint16', tokenizer_sha256=digest) as writer:
            writer.append_document([i % 32 for i in range(137)])
        build_and_save_indices(IndexedTokenCorpus(corpus / split), corpus / 'indices', 8, prefix=split, shuffle=False)
    (corpus / '_SUCCESS').touch()
    settings = dict(experiment_name='tiny', model=dict(vocab_size=32, context_length=8,
        d_model=32, n_layers=1, n_heads=4, n_kv_heads=2, d_ff=64),
        parallelism=dict(dp_strategy='ddp', tp_size=1, pp_size=1),
        training=dict(device='cpu', precision='fp32', micro_batch_size=2,
            gradient_accumulation_steps=2, max_steps=None, warmup_steps=None,
            checkpoint_interval=1, eval_interval=1, eval_batches=1, log_interval=1),
        budget=dict(world_size=4, target_tokens=129, warmup_ratio=0.05),
        data=dict(corpus_dir=str(corpus), tokenizer_path=str(tokenizer)),
        output=dict(root_dir=str(tmp_path / 'runs')))
    path = tmp_path / 'tiny.yaml'
    path.write_text(yaml.safe_dump(settings), encoding='utf-8')
    return path, settings, tmp_path / 'runs' / 'tiny', digest


def test_dry_run_budget_and_guards(experiment):
    path, settings, root, _ = experiment
    result = run_experiment(path, mode='formal', run_id='plan', world_size=4, dry_run=True)
    assert result['budget'] == dict(global_batch_size=16, tokens_per_step=128,
        target_tokens=129, planned_tokens=256, max_steps=2, warmup_steps=0)
    assert not root.exists()
    with pytest.raises(ValueError, match='world-size'):
        run_experiment(path, mode='formal', run_id='plan', world_size=4)
    with pytest.raises(ValueError, match='Pilot requires'):
        run_experiment(path, mode='pilot', run_id='plan', dry_run=True)
    with pytest.raises(ValueError, match='run ID'):
        run_experiment(path, mode='pilot', run_id='../bad', pilot_steps=1, dry_run=True)
    settings['training']['max_steps'] = 2
    with pytest.raises(ValueError, match='authoritative'):
        resolve_training_config(settings, 4, mode='formal')


def test_run_outputs_and_resume(experiment, monkeypatch):
    path, _, root, digest = experiment
    kwargs = dict(mode='pilot', pilot_steps=3, pilot_warmup=1)
    run_experiment(path, run_id='reference', **kwargs)
    save = Trainer.save_checkpoint
    def interrupt(self, path):
        save(self, path)
        if self.global_step == 1:
            raise RuntimeError('simulated interruption')
    with monkeypatch.context() as patch:
        patch.setattr(Trainer, 'save_checkpoint', interrupt)
        with pytest.raises(RuntimeError, match='simulated interruption'):
            run_experiment(path, run_id='resumed', **kwargs)
    run = root / 'resumed'
    cp = run / 'checkpoints' / 'checkpoint_step_1.pt'
    with pytest.raises(FileExistsError):
        run_experiment(path, run_id='resumed', **kwargs)
    with pytest.raises(ValueError, match='latest checkpoint'):
        run_experiment(path, run_id='resumed', resume=root/'reference'/'checkpoints'/'checkpoint_step_3.pt', **kwargs)
    with pytest.raises(ValueError, match='Resolved configuration differs'):
        run_experiment(path, run_id='resumed', resume=cp, **{**kwargs, 'pilot_steps': 4})
    run_experiment(path, run_id='resumed', resume=cp, **kwargs)
    manifest = json.loads((run/'experiment_manifest.json').read_text(encoding='utf-8'))
    assert [s['start_step'] for s in manifest['sessions']] == [0, 1]
    assert all(s['tokenizer_sha256'] == digest and s['dataset_sha256'] for s in manifest['sessions'])
    assert manifest['budget']['planned_tokens'] == 96
    assert manifest['sessions'][0]['model_parameters'] > 0
    with (run/'checkpoints'/'training_metrics.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    assert [(int(r['step']),r['event']) for r in rows] == [(1,'train'),(1,'eval'),(2,'train'),(2,'eval'),(3,'train'),(3,'eval'),(3,'summary')]
    for key in ('model','optimizers'):
        expected = torch.load(root/'reference'/'checkpoints'/'checkpoint_step_3.pt', weights_only=True, map_location='cpu')
        actual = torch.load(run/'checkpoints'/'checkpoint_step_3.pt', weights_only=True, map_location='cpu')
        assert_state_close(actual[key], expected[key])
    with pytest.raises(ValueError, match='latest checkpoint'):
        run_experiment(path, run_id='resumed', resume=cp, **kwargs)


def test_cli_ddp_manifest(experiment):
    path, _, root, _ = experiment
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    result = subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone',
        '--nproc-per-node=2', '-m', 'Workflows.Phase_B_Base_Model_Scaling.workflow04_run_experiment',
        '--config', str(path), '--mode','pilot','--run-id','ddp','--pilot-steps','2'],
        env=env, capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
    run = root/'ddp'
    manifest = json.loads((run/'experiment_manifest.json').read_text(encoding='utf-8'))
    assert len(manifest['sessions']) == 1
    assert manifest['sessions'][0]['dp_size'] == 2
    assert manifest['budget']['planned_tokens'] == 128
    assert (run/'checkpoints'/'checkpoint_step_2.pt').is_file()
    with (run/'checkpoints'/'training_metrics.csv').open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 5
    assert int(rows[-1]['tokens_seen']) == 128


def test_stage04_resolved_config_legacy_wire_format(experiment):
    path, _, _, _ = experiment
    resolved = run_experiment(path, mode='pilot', run_id='wire', pilot_steps=2, world_size=2, dry_run=True)
    assert resolved['parallelism'] == dict(world_size=2, tp_size=1, pp_size=1, dp_strategy='ddp')
