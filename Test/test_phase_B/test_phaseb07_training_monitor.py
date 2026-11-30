"""B06.11：真实小模型、CSV、恢复及可选日志工具，不依赖下载或多 GPU。"""
import csv
import random
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from Test.test_phase_B.test_phaseb04_mixed_precision import make_trainer
from Step04_training_pipeline.pipeline10_monitor import TrainingMonitor
from Step04_training_pipeline.pipeline08_pretrain import build_dataloaders, run_pretraining
from Step02_data.data02_binary_writer import TokenBinWriter
from Step02_data.data03_indexed_corpus import IndexedTokenCorpus
from Step02_data.data04_index_builder import build_and_save_indices
from Workflows.Phase_B_Base_Model_Scaling.workflow03_verify_distributed_resume import assert_state_close


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_csv_and_resume(tmp_path):
    trainer = make_trainer()
    trainer.config = replace(trainer.config, log_interval=3, eval_interval=2,
                             eval_batches=1, checkpoint_interval=2, checkpoint_dir=str(tmp_path))
    path = tmp_path / "metrics.csv"
    with TrainingMonitor(trainer, path) as monitor:
        trainer.train(monitor=monitor)
    expected = read_rows(path)
    assert [(int(r['step']), r['event']) for r in expected] == [(1,'train'),(2,'eval'),(3,'train'),(4,'train'),(4,'eval'),(4,'summary')]
    assert [int(r['window_steps']) for r in expected if r['event']=='train'] == [1,2,1]
    assert all(int(r['tokens_seen']) == int(r['step'])*32 for r in expected)
    for r in expected:
        assert r['peak_allocated_bytes'] == r['peak_reserved_bytes'] == ''
        if r['event']=='train':
            assert float(r['tokens_per_s']) == pytest.approx(32/float(r['step_time_s']))
        if r['event']=='eval':
            assert float(r['perplexity']) == pytest.approx(torch.exp(torch.tensor(float(r['val_loss']))).item())
    assert float(expected[-1]['session_wall_s']) >= float(expected[-1]['session_train_s']) > 0
    resumed = make_trainer()
    resumed.config = trainer.config
    resumed.load_checkpoint(tmp_path / 'checkpoint_step_2.pt')
    with TrainingMonitor(resumed, path, resume=True) as monitor:
        resumed.train(monitor=monitor)
    rows = read_rows(path)
    assert rows[:2] == expected[:2]
    assert [(r['step'],r['event']) for r in rows] == [(r['step'],r['event']) for r in expected]
    assert int(rows[2]['window_steps']) == 1  # 新会话仅计真实执行的 step
    assert_state_close(trainer.raw_model.state_dict(), resumed.raw_model.state_dict())
    for name in trainer.optimizers:
        assert_state_close(trainer.optimizers[name].state_dict(), resumed.optimizers[name].state_dict())
    with pytest.raises(FileExistsError):
        with TrainingMonitor(trainer, path):
            pass


def test_resume_without_old_csv(tmp_path):
    trainer = make_trainer()
    trainer.config = replace(trainer.config, log_interval=1)
    trainer.train_step()
    with TrainingMonitor(trainer, tmp_path/'new.csv', resume=True) as monitor:
        trainer.train(save_checkpoints=False, monitor=monitor)
    rows = read_rows(tmp_path/'new.csv')
    assert int(rows[0]['step']) == 2
    assert int(rows[0]['tokens_seen']) == 64


def test_eval_batch_and_legacy_checkpoint(tmp_path):
    trainer = make_trainer()
    corpus = tmp_path/'corpus'
    for split in ('train','val'):
        with TokenBinWriter(corpus/split, dtype='uint16') as writer:
            writer.append_document([i % 32 for i in range(137)])
        build_and_save_indices(IndexedTokenCorpus(corpus/split), corpus/'indices', 8, prefix=split, shuffle=False)
    (corpus/'_SUCCESS').touch()
    config = replace(trainer.config, eval_batch_size=3, checkpoint_dir=str(tmp_path/'run'),
                     eval_batches=1, log_interval=2)
    train, val = build_dataloaders(corpus, corpus/'indices', trainer.raw_model.config, config)
    assert next(iter(train))[0].shape == (2,8)
    assert next(iter(val))[0].shape == (3,8)
    run_pretraining(trainer.raw_model.config, config, corpus)
    assert (tmp_path/'run'/'training_metrics.csv').is_file()
    trainer.train_step()
    path = tmp_path/'legacy.pt'
    trainer.save_checkpoint(path)
    payload = torch.load(path, weights_only=True)
    payload['training_config'].pop('eval_batch_size')
    torch.save(payload,path)
    resumed = make_trainer()
    resumed.config = replace(resumed.config, eval_batch_size=2)
    resumed.load_checkpoint(path)
    resumed.config = replace(resumed.config, eval_batch_size=3)
    with pytest.raises(ValueError, match='eval_batch_size'):
        resumed.load_checkpoint(path)


def test_optional_wandb_rng_and_metrics(tmp_path, monkeypatch):
    trainer = make_trainer()
    trainer.config = replace(trainer.config, log_interval=1, wandb_project='test')
    logs = []
    def disturb(*args, **kwargs):
        random.random()
        torch.rand(1)
    run = SimpleNamespace(define_metric=disturb, log=lambda row: (logs.append(row), disturb()), finish=disturb)
    def init(**kwargs):
        disturb()
        return run
    monkeypatch.setitem(sys.modules,'wandb',SimpleNamespace(init=init))
    state = random.getstate(), torch.get_rng_state()
    with TrainingMonitor(trainer,tmp_path/'wandb.csv') as monitor:
        monitor.start_step()
        trainer.global_step = 1
        monitor.end_step({'train_loss': 1.0}, True)
    assert random.getstate() == state[0]
    assert torch.equal(torch.get_rng_state(), state[1])
    assert logs[0]['global_step'] == 1
    assert logs[0]['train_loss'] == 1.0


def test_stage04_direct_entry_protects_existing_output(tmp_path):
    trainer = make_trainer()
    corpus = tmp_path / 'corpus'
    for split in ('train', 'val'):
        with TokenBinWriter(corpus / split, dtype='uint16') as writer:
            writer.append_document([i % 32 for i in range(137)])
        build_and_save_indices(IndexedTokenCorpus(corpus / split), corpus / 'indices', 8, prefix=split, shuffle=False)
    (corpus / '_SUCCESS').touch()
    output = tmp_path / 'run'
    output.mkdir()
    checkpoint = output / 'checkpoint_step_1.pt'
    checkpoint.write_bytes(b'original checkpoint')
    config = replace(trainer.config, checkpoint_dir=str(output))
    with pytest.raises(FileExistsError, match='already exists'):
        run_pretraining(trainer.raw_model.config, config, corpus)
    assert checkpoint.read_bytes() == b'original checkpoint'
    assert list(output.iterdir()) == [checkpoint]


def test_v2_output_guard_before_model_or_dataset(tmp_path):
    trainer = make_trainer()
    output = tmp_path / 'run'
    output.mkdir()
    (output / 'checkpoint_step_1.pt').write_bytes(b'original')
    config = replace(trainer.config, checkpoint_dir=str(output))
    with pytest.raises(FileExistsError, match='already exists'):
        run_pretraining(trainer.raw_model.config, config, tmp_path / 'missing')
    assert (output / 'checkpoint_step_1.pt').read_bytes() == b'original'
