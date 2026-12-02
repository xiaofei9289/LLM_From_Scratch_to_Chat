"""只验证编排及数据身份，不把合成文件测试当作目标 GPU 验收。"""
import hashlib
from pathlib import Path
import json

import pytest
import yaml
from Workflows.Phase_B_Base_Model_Scaling import workflow11_final_training_readiness as w


def inventory_for(root, name='formal/a.bin', data=b'abc'):
    p = root/name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return {'source_root':'/source/data', 'files':[{'path':name,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}],
            'file_count':1,'total_bytes':len(data)}


def test_freeze_prepared_inventory(tmp_path):
    run = tmp_path / 'formal_preparation' / 'fresh'
    prepared = run / 'prepared'
    prepared.mkdir(parents=True)
    (prepared / '_SUCCESS').touch()
    (prepared / 'source_manifest.json').write_text('{"files":[]}')
    w.write_json(run / 'EXP001_accepted.json', dict(
        experiment='EXP001', prepared_dir=str(prepared), raw_records=[], evidence=[],
    ))
    inventory = w.freeze_inventory(tmp_path, run)
    path = tmp_path / 'inventory.json'
    w.write_json(path, inventory)
    assert w.load_inventory(path) == inventory
    assert w.verify_inventory(inventory, tmp_path)['inventory_sha256'] == w.inventory_digest(inventory)
    assert inventory['file_count'] == 3


def test_verify_and_corruption(tmp_path):
    inventory = inventory_for(tmp_path)
    assert w.verify_inventory(inventory, tmp_path)['status'] == 'PASS'
    (tmp_path/'formal/a.bin').write_bytes(b'xyz')
    with pytest.raises(ValueError, match='damaged'):
        w.verify_inventory(inventory, tmp_path)
    (tmp_path/'formal/a.bin').unlink()
    with pytest.raises(ValueError, match='damaged'):
        w.verify_inventory(inventory, tmp_path)


@pytest.mark.parametrize('name', ['../escape','/absolute','formal/../../escape','a\\b','a//b','.'])
def test_unsafe_path(name):
    with pytest.raises(ValueError):
        w.relative_path(name)


def test_symlink_escape(tmp_path):
    outside = tmp_path/'outside'
    outside.mkdir()
    root = tmp_path/'root'
    root.mkdir()
    try:
        (root/'link').symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip('Symlink not supported by test host')
    with pytest.raises(ValueError, match='escapes'):
        w.local_path(root, 'link/a')


def test_inventory_duplicate_and_total(tmp_path):
    inventory = inventory_for(tmp_path)
    inventory['files'] *= 2
    inventory['file_count'] = 2
    inventory['total_bytes'] = 6
    with pytest.raises(ValueError, match='Invalid inventory'):
        w.validate_inventory(inventory)
    inventory['files'] = inventory['files'][:1]
    with pytest.raises(ValueError, match='count or total'):
        w.validate_inventory(inventory)


def test_rebind_preserves_original(tmp_path):
    inventory = {'source_root':'/source/data'}
    original = {'a':'/source/data/formal_v001/x','b':['/source/data/formal_v002/y','https://x'], 'c':'/source/data_other/z'}
    bound = w.rebind(original, inventory, tmp_path)
    assert bound['a'] == str(tmp_path/'formal_v001/x')
    assert bound['b'] == [str(tmp_path/'formal_v002/y'),'https://x']
    assert original['a'] == '/source/data/formal_v001/x'
    assert bound['c'] == original['c']


def test_prepared_config_rebind(tmp_path):
    run = 'formal_preparation/fresh'
    inventory = dict(source_root='/data/source', prepared_run=run)
    (tmp_path / run).mkdir(parents=True)
    config = tmp_path / run / 'prepared.yaml'
    config.write_text(yaml.safe_dump(dict(
        training=dict(micro_batch_size=8, gradient_accumulation_steps=4),
        data=dict(corpus_dir=f'/data/source/{run}/dataset'),
        budget=dict(world_size=4, target_tokens=10000),
        output=dict(root_dir='/data/source/outputs'),
    )))
    w.write_json(tmp_path / run / 'EXP001_accepted.json', dict(
        experiment='EXP001', prepared_config=f'/data/source/{run}/prepared.yaml',
        plan=dict(budget=dict(global_batch_size=128)),
    ))
    settings, accepted, original = w.load_prepared('EXP001', inventory, tmp_path, 2, tmp_path/'outputs')
    assert settings['budget'] == dict(world_size=2, target_tokens=10000)
    assert 2*settings['training']['micro_batch_size']*settings['training']['gradient_accumulation_steps'] == 128
    assert settings['data']['corpus_dir'] == str(tmp_path / run / 'dataset')
    assert yaml.safe_load(Path(original).read_text())['budget']['world_size'] == 4
    with pytest.raises(ValueError, match='not divisible'):
        w.load_prepared('EXP001', inventory, tmp_path, 3, tmp_path/'outputs')


def test_candidate_selection():
    assert w.candidate_batches(128,4,[1,2,3,4,8],8) == [1,2,4,8]
    rows = [dict(status='PASS',tokens_per_s=100,peak_reserved_bytes=90),
            dict(status='PASS',tokens_per_s=200,peak_reserved_bytes=95),
            dict(status='FAIL'),dict(status='PASS',tokens_per_s=80,peak_reserved_bytes=50)]
    assert w.select_best(rows,100,.90) == rows[0]
    with pytest.raises(RuntimeError):
        w.select_best(rows[:3],100,.5)


def test_backup_receipt_same_root(tmp_path):
    inventory = inventory_for(tmp_path)
    receipt = w.verify_inventory(inventory,tmp_path)
    with pytest.raises(ValueError, match='overlap'):
        w.check_backup_receipt(receipt,inventory,tmp_path)
    receipt['inventory_sha256'] = 'bad'
    with pytest.raises(ValueError,match='does not match'):
        w.check_backup_receipt(receipt,inventory,tmp_path)


def test_default_options():
    options = yaml.safe_load(w.DEFAULT_CONFIG.read_text())
    w.validate_options(options)
    options['pilot_pause_step'] = options['pilot_steps']
    with pytest.raises(ValueError, match='Pilot'):
        w.validate_options(options)


def test_compare_pilot_loss_and_identity():
    base = dict(dataset_sha256='a',tokenizer_sha256='b',steps=2,metrics=[dict(train_loss=2)],validation=dict(val_loss=2))
    # 不依赖真正 checkpoint 的可选优化 loss 对照。
    w.compare_pilots(base, {**base,'metrics':[dict(train_loss=2.01)]}, strict=False, rtol=.02, atol=.02)
    with pytest.raises(ValueError,match='identity'):
        w.compare_pilots(base,{**base,'dataset_sha256':'x'},strict=False)
    with pytest.raises(ValueError,match='metric'):
        w.compare_pilots(base,{**base,'metrics':[dict(train_loss=5)]},strict=False)



def pilot_fixture(tmp_path, pause=None, bad=False):
    import csv
    run = tmp_path / 'run'
    (run / 'checkpoints').mkdir(parents=True)
    sessions = [{'status': 'completed' if pause is None else 'paused', 'start_step': 0,
                 'dataset_sha256': 'd', 'tokenizer_sha256': 't'}]
    if pause is not None:
        sessions.append({'status': 'completed', 'start_step': pause})
    w.write_json(run / 'experiment_manifest.json', {'status': 'completed', 'sessions': sessions})
    fields = ['event','step','train_loss','grad_norm','adamw_lr','muon_lr','tokens_per_s',
              'val_loss','perplexity','peak_reserved_bytes']
    with (run / 'checkpoints/training_metrics.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for step in range(1, 9):
            rate = 10 if step in (1,2,5,6) else 100
            writer.writerow(dict(event='train', step=step, train_loss='nan' if bad and step==1 else 2,
                                 grad_norm=1, adamw_lr=.001, muon_lr=.002,
                                 tokens_per_s=rate, peak_reserved_bytes=10))
        writer.writerow(dict(event='eval', step=8, val_loss=2, perplexity=7.4, peak_reserved_bytes=10))
    return run


def test_pilot_measurement_warmup(tmp_path):
    run = pilot_fixture(tmp_path)
    assert w.read_pilot(run, 8, measurement_warmup=2)['steady_tokens_per_s'] == pytest.approx(6/(2/10+4/100))


def test_resumed_pilot_measurement_warmup(tmp_path):
    run = pilot_fixture(tmp_path, pause=4)
    assert w.read_pilot(run, 8, 4, measurement_warmup=2)['steady_tokens_per_s'] == pytest.approx(100)


def test_invalid_measurement_warmup():
    options = yaml.safe_load(w.DEFAULT_CONFIG.read_text())
    options['pilot_measurement_warmup'] = options['pilot_pause_step']
    with pytest.raises(ValueError, match='measurement'):
        w.validate_options(options)


def test_pilot_nonfinite_metrics(tmp_path):
    with pytest.raises(ValueError, match='nonfinite'):
        w.read_pilot(pilot_fixture(tmp_path, bad=True), 8, measurement_warmup=2)


def test_final_benchmark_selection():
    base = dict(status='PASS', tokens_per_s=98, peak_reserved_bytes=70, optimize=[])
    opt = dict(status='PASS', tokens_per_s=100, peak_reserved_bytes=80, optimize=['compile_model'])
    bad = dict(status='PASS', tokens_per_s=200, peak_reserved_bytes=95, optimize=[])
    assert w.top_candidates([base,opt,bad], 100, .9) == [opt,base]
    assert w.select_final([base,opt,bad], 100, .9) == base
    assert w.select_final([base,{**opt,'tokens_per_s':120}], 100, .9)['optimize'] == ['compile_model']


def test_global_batch_preserved_for_candidates():
    for batch in (128, 256):
        for dp in (1,2,4,8):
            for micro in w.candidate_batches(batch, dp, [2,4,8], 16):
                assert dp * micro * (batch//(dp*micro)) == batch


@pytest.mark.parametrize('optional', [False, True])
def test_command_failure_is_not_pass(tmp_path, monkeypatch, optional):
    from types import SimpleNamespace
    class FailedProcess:
        pid = 123
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def wait(self, timeout=None): return 7
    obj = w.Readiness.__new__(w.Readiness)
    obj.out = tmp_path
    obj.options = {'command_timeout_seconds': 1}
    obj.args = SimpleNamespace(world_size=1)
    obj.report = {'commands': []}
    monkeypatch.setattr(w.subprocess, 'Popen', lambda *a, **k: FailedProcess())
    if optional:
        assert obj.run('failure', 'unused', [], optional=True) is False
    else:
        with pytest.raises(RuntimeError, match='failed'):
            obj.run('failure', 'unused', [])
    assert obj.report['commands'][0]['status'] == 'FAIL'


def test_no_go_on_execute_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(w.sys, 'platform', 'linux')
    for name in ('RANK','LOCAL_RANK','WORLD_SIZE'):
        monkeypatch.delenv(name, raising=False)
    receipt = tmp_path/'receipt.json'
    w.write_json(receipt, {})
    def fail(self):
        raise RuntimeError('synthetic Pilot failure')
    monkeypatch.setattr(w.Readiness, 'execute', fail)
    out = tmp_path/'readiness'
    inventory = tmp_path/'inventory.json'
    w.write_json(inventory, {**inventory_for(tmp_path), 'prepared_run': 'formal_preparation/fresh'})
    with pytest.raises(RuntimeError, match='synthetic Pilot failure'):
        w.main(['run','--inventory',str(inventory),'--experiment','EXP001','--data-root',str(tmp_path),'--backup-receipt',str(receipt),
                '--confirm-independent-backup','--world-size','1','--output-dir',str(out),
                '--formal-output-root',str(tmp_path/'formal'),'--hourly-price','0','--currency','CNY'])
    report = w.read_json(out/'readiness_report.json')
    assert report['status'] == 'FAIL'
    assert report['formal_training_authorized'] is False


@pytest.mark.parametrize('exp', w.EXPERIMENTS)
def test_execute_only_selected_experiment(tmp_path, monkeypatch, exp):
    from types import SimpleNamespace
    import sys
    module = w.MODULE + 'workflow07_check_cloud_readiness'
    monkeypatch.setitem(sys.modules, module, SimpleNamespace(check_devices=lambda dp: {'ok': True, 'devices': [{'memory_bytes': 100}]}))
    monkeypatch.setattr(w, 'runtime_identity', lambda size: {'size': size})
    obj = w.Readiness.__new__(w.Readiness)
    obj.args = SimpleNamespace(world_size=2, experiment=exp)
    obj.root = obj.out = tmp_path
    obj.inventory = {'prepared_run': 'formal_preparation/fresh'}
    obj.report = {'experiments': {}, 'backup_receipt': {}, 'formal_training_authorized': False}
    marker = tmp_path / f'formal_preparation/fresh/{exp}_accepted.json'
    marker.parent.mkdir(parents=True)
    w.write_json(marker, {'plan': {'model_parameters': 10}})
    monkeypatch.setattr(w, 'verify_inventory', lambda *args: {'status': 'PASS'})
    monkeypatch.setattr(w, 'check_backup_receipt', lambda *args: None)
    obj.run = lambda *args, **kwargs: False  # optional CUDA tests unavailable in this synthetic test
    calls = []
    def experiment(selected, memory):
        calls.append(selected)
        obj.report['experiments'][selected] = {'status': 'PASS', 'estimated_training_hours': 2, 'estimated_training_cost': 3}
    obj.experiment = experiment
    obj.execute()
    assert calls == [exp]
    assert set(obj.report['experiments']) == {exp}
    assert obj.report['pilot_disk_estimate_bytes'] == 600
    assert obj.report['status'] == 'PASS_PENDING_MANUAL_FREEZE'
    assert obj.report['formal_training_authorized'] is False
    assert obj.report['estimated_total_training_hours'] == 2
    # A missing, failed, or extra experiment result cannot satisfy the selected gate.
    for rows in ({}, {exp: {'status':'FAIL'}}, {exp: {'status':'PASS'}, 'OTHER': {'status':'PASS'}}):
        obj.report['status'] = 'RUNNING'
        obj.report['experiments'] = {}
        obj.experiment = lambda *args: obj.report['experiments'].update(rows)
        with pytest.raises(RuntimeError, match='selected experiment did not pass'):
            obj.execute()
        assert obj.report['status'] != 'PASS_PENDING_MANUAL_FREEZE'


@pytest.mark.parametrize('exp', w.EXPERIMENTS)
def test_independent_performance_search(tmp_path, monkeypatch, exp):
    from types import SimpleNamespace
    import sys
    settings = {'training': {'micro_batch_size': 8}}
    budget = {'global_batch_size': 128, 'planned_tokens': 65536, 'max_steps': 1}
    plan = {'budget': budget, 'disk_estimate_ok': True, 'tokenizer_sha256': 't', 'model_parameters': 10}
    accepted = {'stats': {'tokenizer_sha256': 't'}, 'plan': plan}
    monkeypatch.setattr(w, 'load_prepared', lambda *args: (settings, accepted, 'source.yaml'))
    monkeypatch.setitem(sys.modules, w.MODULE + 'workflow07_check_cloud_readiness', SimpleNamespace(check_plan=lambda *a, **kw: plan))
    obj = w.Readiness.__new__(w.Readiness)
    obj.args = SimpleNamespace(world_size=2, formal_output_root=tmp_path)
    obj.root = obj.out = tmp_path
    obj.inventory = {'prepared_run': 'formal_preparation/fresh'}
    obj.options = yaml.safe_load(w.DEFAULT_CONFIG.read_text())
    obj.report = {'experiments': {}, 'optional_cuda_tests': {'fused': True, 'compile': True}}
    calls = []
    def benchmark(name, config, micro, accumulation, flags, **kw):
        assert micro * accumulation * 2 == 128
        calls.append((name, micro, list(flags), kw))
        return dict(status='PASS', micro_batch_size=micro, accumulation_steps=accumulation,
                    optimize=flags, peak_reserved_bytes=10, tokens_per_s=100+micro+len(flags)*10)
    obj.benchmark = benchmark
    def stop_at_pilot(*args, **kwargs):
        raise RuntimeError('synthetic stop before real Pilot')
    obj.pilot = stop_at_pilot
    with pytest.raises(RuntimeError, match='synthetic stop'):
        obj.experiment(exp, 100)
    assert set(obj.report['experiments']) == {exp}
    assert {micro for name,micro,flags,kw in calls if '_mb' in name} == {2,4,8,16,32,64}
    assert len([1 for name,micro,flags,kw in calls if '_opt' in name]) == 3
    assert len([1 for name,micro,flags,kw in calls if kw.get('final')]) == 3
    assert all(name.startswith(exp+'_') for name, *_ in calls)
    assert obj.report['experiments'][exp]['status'] == 'RUNNING'
    assert not (tmp_path/f'{exp}_formal_candidate.yaml').exists()


@pytest.mark.parametrize('value', [None, 'ALL', 'EXP004'])
def test_run_requires_explicit_valid_experiment(value):
    args = ['run','--data-root','/tmp/data','--backup-receipt','/tmp/receipt.json',
            '--confirm-independent-backup','--world-size','2','--output-dir','/tmp/out',
            '--formal-output-root','/tmp/formal','--hourly-price','0','--currency','CNY']
    if value is not None:
        args.extend(['--experiment', value])
    with pytest.raises(SystemExit) as exc:
        w.main(args)
    assert exc.value.code == 2
