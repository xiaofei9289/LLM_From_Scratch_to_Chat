"""B06 Final Hardening / B07-A：缺陷回归、实际数据准备与可控续训。"""
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch
import yaml

from Experiment_Settings.config_loader.config_loader import resolve_training_config
from Experiment_Settings.experiment_runner import run_experiment
from Step04_training_pipeline.pipeline01_configure import TrainingConfig
from Step04_training_pipeline.pipeline05_checkpoint import prune_checkpoints
from Step04_training_pipeline.pipeline10_monitor import TrainingMonitor
from Test.test_phase_B.test_phaseb04_mixed_precision import make_trainer
from Test.test_phase_B.test_phaseb08_experiment_runner import experiment
from Workflows.Phase_B_Base_Model_Scaling.workflow05_prepare_experiment_data import (
    audit_corpus, prepare_experiment_data, mutable_hf_urls,
)
from Step00_corpus.corpus00_config import SourceConfig
from Step00_corpus.corpus01_sources import resolve_sources
from Workflows.Phase_B_Base_Model_Scaling.workflow03_verify_distributed_resume import assert_state_close


@pytest.mark.parametrize('field,value', [('micro_batch_size',1.5), ('gradient_accumulation_steps',True), ('max_steps',3.2), ('warmup_steps',False), ('keep_last_n_checkpoints',0), ('eval_batch_size',2.5)])
def test_invalid_discrete_training_config(field,value):
    with pytest.raises(ValueError, match=field):
        TrainingConfig(**{field:value})


@pytest.mark.parametrize('field', ['micro_batch_size','gradient_accumulation_steps'])
def test_budget_rejects_fractional_count(experiment, field):
    _, settings, _, _ = experiment
    settings['training'][field] = 1.5
    with pytest.raises(ValueError, match=field):
        resolve_training_config(settings,4,mode='formal')


def test_checkpoint_retention(tmp_path):
    for step in (1,2,10,20):
        (tmp_path/f'checkpoint_step_{step}.pt').touch()
    for name in ('manual.pt','checkpoint_step_bad.pt','checkpoint_step_30.pt.tmp'):
        (tmp_path/name).touch()
    prune_checkpoints(tmp_path,2)
    assert {p.name for p in tmp_path.iterdir()} == {'checkpoint_step_10.pt','checkpoint_step_20.pt','manual.pt','checkpoint_step_bad.pt','checkpoint_step_30.pt.tmp'}
    trainer = make_trainer()
    trainer.config = replace(trainer.config, checkpoint_dir=str(tmp_path/'run'), checkpoint_interval=1, keep_last_n_checkpoints=2)
    trainer.train()
    assert {p.name for p in (tmp_path/'run').glob('*.pt')} == {'checkpoint_step_3.pt','checkpoint_step_4.pt'}


def test_wandb_only_no_csv(tmp_path,monkeypatch):
    trainer=make_trainer()
    trainer.config=replace(trainer.config,log_csv=False,wandb_project='test')
    logs=[]
    run=SimpleNamespace(define_metric=lambda *a,**kw:None, log=logs.append, finish=lambda **kw:None)
    monkeypatch.setitem(sys.modules,'wandb',SimpleNamespace(init=lambda **kw:run))
    with TrainingMonitor(trainer,tmp_path/'metrics.csv') as monitor:
        trainer.train(save_checkpoints=False,monitor=monitor)
    assert not (tmp_path/'metrics.csv').exists()
    assert logs and logs[-1]['global_step']==trainer.global_step


def test_pause_resume_snapshot_and_manifest(experiment):
    path,settings,root,digest=experiment
    kwargs=dict(mode='pilot',pilot_steps=3,pilot_warmup=1)
    run_experiment(path,run_id='continuous',**kwargs)
    run_experiment(path,run_id='paused',stop_after_step=1,**kwargs)
    run=root/'paused'
    manifest=json.loads((run/'experiment_manifest.json').read_text())
    assert manifest['status']=='paused'
    assert manifest['sessions'][0]['usable_train_tokens']==136
    assert hashlib.sha256((run/'tokenizer.json').read_bytes()).hexdigest()==digest
    Path(settings['data']['tokenizer_path']).unlink()  # 原始词表不再存在，使用 run 快照
    run_experiment(path,run_id='paused',resume=run/'checkpoints'/'checkpoint_step_1.pt',**kwargs)
    manifest=json.loads((run/'experiment_manifest.json').read_text())
    assert [s['status'] for s in manifest['sessions']]==['paused','completed']
    assert manifest['status']=='completed'
    expected=torch.load(root/'continuous'/'checkpoints'/'checkpoint_step_3.pt',weights_only=True,map_location='cpu')
    actual=torch.load(run/'checkpoints'/'checkpoint_step_3.pt',weights_only=True,map_location='cpu')
    for key in ('model','optimizers'):
        assert_state_close(expected[key],actual[key])


def _raw_fixture(tmp_path):
    train=tmp_path/'train.jsonl'; val=tmp_path/'val.jsonl'; bench=tmp_path/'bench.jsonl'
    for path,docs in [(train,['the quick brown fox jumps over the lazy dog '+str(i) for i in range(30)]),
                      (val,['a completely separate validation passage with enough characters '+str(i) for i in range(10)]),
                      (bench,['independent benchmark question and answer'])]:
        path.write_text(''.join(json.dumps({'text':d})+'\n' for d in docs),encoding='utf-8')
    return train,val,bench


def test_corpus_audit_exact_overlap(tmp_path):
    train,val,bench=_raw_fixture(tmp_path)
    val.write_text(train.read_text(),encoding='utf-8')
    source=SourceConfig(train_source=train,val_source=val,use_manifest=False)
    audit=audit_corpus(resolve_sources(source),benchmark_files=[bench])
    assert audit['train_val_overlap']==30 and audit['train_benchmark_overlap']==0
    assert audit['benchmark_checked']
    assert mutable_hf_urls(SourceConfig(train_source='https://huggingface.co/datasets/a/b/resolve/main/train.parquet'))
    assert not mutable_hf_urls(SourceConfig(train_source='https://huggingface.co/datasets/a/b/resolve/'+'a'*40+'/train.parquet'))


def test_real_tokenizer_dataset_pilot(tmp_path):
    pytest.importorskip('tiktoken')
    from Workflows.Phase_B_Base_Model_Scaling.workflow06_local_pilot import local_pilot
    from Workflows.Phase_B_Base_Model_Scaling.workflow07_check_cloud_readiness import check_plan
    train,val,bench=_raw_fixture(tmp_path)
    settings=yaml.safe_load((Path(__file__).resolve().parents[2]/'Experiment_Settings/pretraining_configures/local_pilot_tiny.yaml').read_text())
    settings['preparation']['source'].update(train_source=str(train),val_source=str(val))
    settings['preparation']['benchmark_sources']=[str(bench)]
    settings['budget'].update(target_tokens=257,warmup_ratio=0.0)
    path=tmp_path/'config.yaml'; path.write_text(yaml.safe_dump(settings))
    result=local_pilot(path,tmp_path/'prepared',run_id='test',steps=3,pause_step=1,output_root=tmp_path/'runs')
    assert result['checkpoint_step']==3 and result['sessions']==['paused','completed']
    plan=check_plan(tmp_path/'prepared'/'prepared_experiment.yaml',1,output_root=tmp_path/'runs')
    assert plan['budget']['planned_tokens']==384 and plan['usable_train_tokens']>0


def test_cloud_plan_without_gpu(experiment, tmp_path):
    from Step04_training_pipeline.pipeline05_checkpoint import dataset_fingerprint
    from Workflows.Phase_B_Base_Model_Scaling.workflow05_prepare_experiment_data import file_identity
    from Workflows.Phase_B_Base_Model_Scaling.workflow07_check_cloud_readiness import check_plan
    path,settings,_,digest=experiment
    corpus=Path(settings['data']['corpus_dir'])
    # 这里只验证 readiness 编排，人工构造准备报告；真实准备由上一测试覆盖。
    (tmp_path/'_SUCCESS').touch()
    stats={'train':{'usable_tokens':136},'val':{'samples':17},'tokenizer_sha256':digest,
           'fingerprint_includes_validation':True,
           'dataset_sha256':dataset_fingerprint(corpus,include_validation=True)}
    (tmp_path/'dataset_stats.json').write_text(json.dumps(stats))
    audit=dict(train_val_overlap=0,train_benchmark_overlap=0,benchmark_checked=True,
               splits={'benchmark':{'documents':1}},scope='exact hashes')
    (tmp_path/'corpus_audit.json').write_text(json.dumps(audit))
    raw=tmp_path/'raw.txt'; raw.write_text('raw source')
    (tmp_path/'source_manifest.json').write_text(json.dumps(dict(mutable_hf_urls=[],files=[file_identity(raw)])))
    plan=check_plan(path,4,output_root=tmp_path)
    assert plan['budget']['planned_tokens']==256
    assert plan['effective_epochs']==pytest.approx(256/136)
    raw.write_text('changed source')
    with pytest.raises(ValueError,match='Source identity'):
        check_plan(path,4,output_root=tmp_path)


def test_rank0_validation_failure_propagates(experiment, tmp_path):
    import os
    import subprocess
    path,_,_,_=experiment
    script=tmp_path/'inject_failure.py'
    script.write_text('''import os, sys
from Experiment_Settings.experiment_runner import run_experiment
from Step04_training_pipeline import pipeline07_trainer

def fail(**kwargs):
    raise OSError("injected validation failure")
pipeline07_trainer.evaluate = fail
try:
    run_experiment(sys.argv[1], mode="pilot", run_id="fault", pilot_steps=2)
except RuntimeError as exc:
    assert "Validation failed: OSError: injected validation failure" in str(exc), str(exc)
    print("PROPAGATED RANK=" + os.environ["RANK"], flush=True)
else:
    raise AssertionError("expected propagated failure")
''',encoding='utf-8')
    root=Path(__file__).resolve().parents[2]
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    env['PYTHONPATH']=str(root)+os.pathsep+env.get('PYTHONPATH','')
    result=subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone','--nproc-per-node=2',str(script),str(path)],
                          cwd=root,env=env,capture_output=True,text=True,timeout=180)
    assert result.returncode==0,result.stdout+result.stderr
    assert 'PROPAGATED RANK=0' in result.stdout and 'PROPAGATED RANK=1' in result.stdout
    manifest=json.loads((tmp_path/'runs'/'tiny'/'fault'/'experiment_manifest.json').read_text())
    assert manifest['status']=='failed' and 'injected validation failure' in manifest['sessions'][0]['error']


def test_prepare_rejects_overlap_before_encoding(experiment, tmp_path):
    path,settings,_,_=experiment
    train,val,bench=_raw_fixture(tmp_path)
    val.write_text(train.read_text(),encoding='utf-8')
    settings['preparation']={'source':{'train_source':str(train),'val_source':str(val)},
                             'tokenizer':{'max_chars':1000,'doc_cap':100},'benchmark_sources':[str(bench)]}
    path.write_text(yaml.safe_dump(settings))
    dest=tmp_path/'rejected'
    with pytest.raises(ValueError,match='Exact train/validation'):
        prepare_experiment_data(path,dest)
    assert not (dest/'_SUCCESS').exists()
    assert json.loads((dest/'corpus_audit.json').read_text())['train_val_overlap']==30
