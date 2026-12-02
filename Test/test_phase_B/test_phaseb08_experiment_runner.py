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
from Step02_data.data09_dataset_manifest import publish_pretraining
from Step02_data.data04_index_builder import build_and_save_indices
from Step04_training_pipeline.pipeline07_base_trainer import Trainer
from Workflows.Phase_B_Base_Model_Scaling.workflow03_verify_distributed_resume import assert_state_close


@pytest.fixture
def experiment(tmp_path):
    # 合成 token 序列与最小词表身份，不依赖下载或 tiktoken。
    tokenizer = tmp_path / 'tokenizer.json'
    tokenizer.write_text(json.dumps(dict(format='byte_bpe_v1', pat_str=r'.', ranks=[bytes([i]).hex() for i in range(32)], special_token_to_id={})), encoding='utf-8')
    digest = hashlib.sha256(tokenizer.read_bytes()).hexdigest()
    corpus = tmp_path / 'corpus'
    for split in ('train', 'val'):
        with TokenBinWriter(corpus / split, dtype='uint16', tokenizer_sha256=digest) as writer:
            writer.append_document([i % 32 for i in range(137)])
        build_and_save_indices(IndexedTokenCorpus(corpus / split), corpus / 'indices', 8, prefix=split, shuffle=False)
    publish_pretraining(corpus, digest, 8, validation=True)
    settings = dict(experiment_name='tiny', model=dict(vocab_size=32, context_length=8,
        d_model=32, n_layers=1, n_heads=4, n_kv_heads=2, d_ff=64),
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
    assert resolved['world_size'] == 2


def test_formal_checkpoint_binds_readiness_and_environment(experiment, monkeypatch):
    from Experiment_Settings import experiment_runner as runner
    from Step02_data.data09_dataset_manifest import dataset_fingerprint
    from Step04_training_pipeline.pipeline05_checkpoint import read_checkpoint
    from Step04_training_pipeline.pipeline09_parallelism.parallel02_runtime import deterministic_runtime_state

    path, settings, root, digest = experiment
    settings['budget']['world_size'] = 1
    preparation = path.parent / 'preparation'
    preparation.mkdir()
    (preparation / '_SUCCESS').touch()
    settings['data']['preparation_dir'] = str(preparation)
    path.write_text(yaml.safe_dump(settings), encoding='utf-8')
    budget = run_experiment(path, mode='formal', run_id='formal', dry_run=True)['budget']
    kwargs = dict(mode='formal', run_id='formal', confirm_formal=True)
    with pytest.raises(ValueError, match='--readiness-report'):
        run_experiment(path, **kwargs)

    monkeypatch.setenv('NVIDIA_TF32_OVERRIDE', '0')
    runtime = {'torch': str(torch.__version__)}
    monkeypatch.setattr(runner, 'runtime_identity', lambda _: runtime)
    corpus = settings['data']['corpus_dir']
    data_sha = dataset_fingerprint(corpus, include_validation=True)
    candidate = dict(status='PASS', candidate_config_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                     plan={'budget': budget}, continuous={'dataset_sha256': data_sha, 'tokenizer_sha256': digest,
                                                        'runtime_policies': [deterministic_runtime_state()]})
    report = dict(status='PASS_PENDING_MANUAL_FREEZE', world_size=1, backup_verified=True,
                  selected_experiment='tiny', experiments={'tiny': candidate},
                  source_identity=runner.source_identity(), runtime_identity=runtime)
    receipt = path.parent / 'readiness_report.json'
    kwargs['readiness_report'] = receipt
    for field, value, error in (
        ('backup_verified', False, 'backup checks'),
        ('world_size', 2, 'world size'),
        ('source_identity', {'source_sha256': 'changed'}, 'source or uv.lock'),
        ('runtime_identity', {'torch': 'different'}, 'environment'),
    ):
        receipt.write_text(json.dumps({**report, field: value}))
        with pytest.raises(ValueError, match=error):
            run_experiment(path, **kwargs)
    receipt.write_text(json.dumps(report))
    raw_config = path.read_bytes()
    path.write_bytes(raw_config + b'\n')
    with pytest.raises(ValueError, match='candidate'):
        run_experiment(path, **kwargs)
    path.write_bytes(raw_config)
    candidate['continuous']['dataset_sha256'] = 'changed'
    receipt.write_text(json.dumps(report))
    with pytest.raises(ValueError, match='dataset_sha256'):
        run_experiment(path, **kwargs)
    assert not root.exists()
    candidate['continuous']['dataset_sha256'] = data_sha
    receipt.write_text(json.dumps(report))

    stats_path = preparation / 'dataset_stats.json'
    stats = dict(fingerprint_includes_validation=True, tokenizer_sha256=digest, dataset_sha256=data_sha)
    stats_path.write_text(json.dumps({**stats, 'dataset_sha256': 'changed'}))
    with pytest.raises(ValueError, match='Prepared data report differs'):
        run_experiment(path, **kwargs)
    assert not (root / 'formal').exists()
    stats_path.write_text(json.dumps(stats))

    save = Trainer.save_checkpoint
    def interrupt(self, checkpoint):
        save(self, checkpoint)
        raise RuntimeError('simulated interruption')
    with monkeypatch.context() as patch:
        patch.setattr(Trainer, 'save_checkpoint', interrupt)
        with pytest.raises(RuntimeError, match='simulated interruption'):
            run_experiment(path, **kwargs)

    run = root / 'formal'
    checkpoint = run / 'checkpoints' / 'checkpoint_step_1.pt'
    saved = read_checkpoint(checkpoint)['formal_identity']
    receipt_bytes = receipt.read_bytes()
    assert saved['readiness_sha256'] == hashlib.sha256(receipt_bytes).hexdigest()
    receipt.write_bytes(receipt_bytes + b'\n')
    with pytest.raises(ValueError, match='identity differs from Checkpoint'):
        run_experiment(path, resume=checkpoint, **kwargs)
    receipt.write_bytes(receipt_bytes)
    run_experiment(path, resume=checkpoint, **kwargs)
    manifest = json.loads((run/'experiment_manifest.json').read_text(encoding='utf-8'))
    assert [session['start_step'] for session in manifest['sessions']] == [0, 1]
    assert all(session['formal_identity'] == saved for session in manifest['sessions'])
