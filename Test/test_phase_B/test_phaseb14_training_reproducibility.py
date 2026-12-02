"""B06.14: config/runtime/checkpoint/manifest and readiness fail-closed tests."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml

from Step04_training_pipeline.pipeline01_configure import TrainingConfig
from Step04_training_pipeline.pipeline09_parallelism import parallel02_runtime as runtime
from Experiment_Settings.experiment_runner import run_experiment
from Test.test_phase_B.test_phaseb08_experiment_runner import experiment
from Test.test_phase_B.test_phaseb04_mixed_precision import make_trainer
from Workflows.Phase_B_Base_Model_Scaling import workflow11_final_training_readiness as w
from Workflows.Phase_B_Base_Model_Scaling.workflow03_verify_distributed_resume import assert_state_close

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def restore_runtime(monkeypatch):
    old = runtime.deterministic_runtime_state()
    saved_env = {k: os.environ.get(k) for k in ('CUBLAS_WORKSPACE_CONFIG', 'NVIDIA_TF32_OVERRIDE')}
    yield
    for key, value in saved_env.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    torch.use_deterministic_algorithms(old['deterministic'], warn_only=old['warn_only'])
    torch.backends.cudnn.benchmark = old['cudnn_benchmark']
    torch.set_float32_matmul_precision(old['matmul_precision'])
    torch.backends.cudnn.allow_tf32 = old['cudnn_allow_tf32']


@pytest.mark.parametrize('bad', [None, 1, 'true'])
def test_invalid_deterministic_config(bad):
    with pytest.raises(ValueError, match='deterministic'):
        TrainingConfig(deterministic=bad)


def test_runtime_policy_and_default(restore_runtime, monkeypatch):
    assert TrainingConfig().deterministic is False
    monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: False)
    runtime.configure_deterministic_runtime(True)
    w.verify_runtime_policy(runtime.deterministic_runtime_state(), True)
    runtime.configure_deterministic_runtime(False)
    assert not torch.are_deterministic_algorithms_enabled()
    with pytest.raises(ValueError, match='policy'):
        w.verify_runtime_policy(runtime.deterministic_runtime_state(), True)


def test_reject_late_cuda_configuration(monkeypatch):
    monkeypatch.delenv('CUBLAS_WORKSPACE_CONFIG', raising=False)
    monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: True)
    with pytest.raises(RuntimeError, match='before CUDA'):
        runtime.configure_deterministic_runtime(True)


def test_checkpoint_flag_and_legacy(tmp_path, restore_runtime, monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: False)
    runtime.configure_deterministic_runtime(True)
    trainer = make_trainer(deterministic=True)
    trainer.train_step()
    path = tmp_path/'checkpoint.pt'
    trainer.save_checkpoint(path)
    state = torch.load(path, weights_only=True)
    assert state['training_config']['deterministic'] is True
    with pytest.raises(ValueError, match='deterministic'):
        make_trainer().load_checkpoint(path)
    make_trainer(deterministic=True).load_checkpoint(path)
    state['training_config'].pop('deterministic')
    torch.save(state, path)
    with pytest.raises(ValueError, match='deterministic'):
        make_trainer(deterministic=True).load_checkpoint(path)
    with pytest.raises(ValueError, match="deterministic"):
        make_trainer().load_checkpoint(path)
    state['training_config']['deterministic'] = False
    torch.save(state, path)
    with pytest.raises(ValueError, match='deterministic'):
        make_trainer(deterministic=True).load_checkpoint(path)


def test_trainer_rejects_unconfigured_runtime(restore_runtime):
    runtime.configure_deterministic_runtime(False)
    with pytest.raises(ValueError, match='Configure deterministic runtime'):
        make_trainer(deterministic=True)


def test_yaml_pretraining_and_resume(experiment, restore_runtime, monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: False)
    path, settings, root, _ = experiment
    settings['training']['deterministic'] = True
    path.write_text(yaml.safe_dump(settings))
    kwargs = dict(mode='pilot', pilot_steps=3, pilot_warmup=1)
    run_experiment(path, run_id='continuous_det', **kwargs)
    run_experiment(path, run_id='resumed_det', stop_after_step=1, **kwargs)
    run = root/'resumed_det'
    cp = run/'checkpoints/checkpoint_step_1.pt'
    settings['training']['deterministic'] = False
    path.write_text(yaml.safe_dump(settings))
    with pytest.raises(ValueError, match='Resolved configuration differs'):
        run_experiment(path, run_id='resumed_det', resume=cp, **kwargs)
    settings['training']['deterministic'] = True
    path.write_text(yaml.safe_dump(settings))
    run_experiment(path, run_id='resumed_det', resume=cp, **kwargs)
    manifest = json.loads((run/'experiment_manifest.json').read_text())
    assert len(manifest['sessions']) == 2
    for session in manifest['sessions']:
        w.verify_runtime_policy(session['runtime_policy'], True)
    a = torch.load(root/'continuous_det/checkpoints/checkpoint_step_3.pt', weights_only=True)
    b = torch.load(run/'checkpoints/checkpoint_step_3.pt', weights_only=True)
    assert b['training_config']['deterministic'] is True
    for key in ('model','optimizers','rank_rng_states','task_identity'):
        assert_state_close(a[key], b[key])


def test_deterministic_ddp_cpu(tmp_path):
    result = subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone',
                             '--nproc-per-node=2', '-m', w.MODULE+'workflow03_verify_distributed_resume',
                             '--device', 'cpu', '--precision', 'bf16', '--deterministic',
                             '--checkpoint', str(tmp_path/'ddp.pt')], cwd=ROOT,
                            env={**os.environ, 'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'},
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout+result.stderr
    assert torch.load(tmp_path/'ddp.pt', weights_only=True)['training_config']['deterministic'] is True


def test_deterministic_benchmark_yaml(experiment, tmp_path):
    path, settings, _, _ = experiment
    settings['training']['deterministic'] = True
    path.write_text(yaml.safe_dump(settings))
    out = tmp_path/'benchmark.json'
    result = subprocess.run([sys.executable, '-m', w.MODULE+'workflow02_benchmark_precision',
                             '--experiment',str(path),'--device','cpu','--precision','bf16',
                             '--warmup','1','--steps','1','--result-json',str(out)], cwd=ROOT,
                            env={**os.environ, 'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'},
                            capture_output=True,text=True,timeout=120)
    assert result.returncode == 0, result.stdout+result.stderr
    w.verify_runtime_policy(json.loads(out.read_text())['runtime_policy'], True)


@pytest.mark.parametrize('extra', [[], ['--gpu-only','--backup-receipt','/tmp/receipt'],
                                    ['--gpu-only','--confirm-independent-backup']])
def test_backup_gate_arguments(extra):
    with pytest.raises(SystemExit) as exc:
        w.main(['run','--experiment','EXP001','--data-root','/tmp/data','--world-size','2',
                '--hourly-price','4','--currency','CNY','--output-dir','/tmp/out',
                '--formal-output-root','/tmp/formal',*extra])
    assert exc.value.code == 2


def test_gpu_only_report_never_authorizes(tmp_path, monkeypatch):
    from types import SimpleNamespace
    module = w.MODULE+'workflow07_check_cloud_readiness'
    monkeypatch.setitem(sys.modules,module,SimpleNamespace(check_devices=lambda dp:{'ok':True,'devices':[{'memory_bytes':100}]}))
    monkeypatch.setattr(w, 'runtime_identity', lambda size: {'size': size})
    obj=w.Readiness.__new__(w.Readiness)
    obj.args=SimpleNamespace(world_size=2,experiment='EXP001',gpu_only=True)
    obj.root=obj.out=tmp_path; obj.inventory={'prepared_run':'formal_preparation/fresh'}
    obj.report={'experiments':{},'backup_receipt':None,'backup_verified':False,'formal_training_authorized':False}
    marker=tmp_path/'formal_preparation/fresh/EXP001_accepted.json'
    marker.parent.mkdir(parents=True); w.write_json(marker,{'plan':{'model_parameters':10}})
    monkeypatch.setattr(w,'verify_inventory',lambda *a:{'status':'PASS'})
    def unexpected(*a): raise AssertionError('backup check must not pretend to verify')
    monkeypatch.setattr(w,'check_backup_receipt',unexpected)
    obj.run=lambda *a,**kw:False
    obj.experiment=lambda exp,memory:obj.report['experiments'].update({exp:{'status':'PASS','estimated_training_hours':1,'estimated_training_cost':4}})
    obj.execute()
    assert obj.report['status']=='GPU_PASS_BACKUP_REQUIRED'
    assert obj.report['backup_verified'] is False and obj.report['formal_training_authorized'] is False
