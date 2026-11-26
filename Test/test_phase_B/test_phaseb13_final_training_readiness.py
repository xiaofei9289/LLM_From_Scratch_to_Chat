"""只验证编排及数据身份，不把合成文件测试当作目标 GPU 验收。"""
import hashlib
from pathlib import Path
import json
from zipfile import ZipFile

import pytest
import yaml
from Workflows.Phase_B_Base_Model_Scaling import workflow11_final_training_readiness as w


def inventory_for(root, name='formal/a.bin', data=b'abc'):
    p = root/name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return {'source_root':'/source/data', 'files':[{'path':name,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}],
            'file_count':1,'total_bytes':len(data)}


def test_frozen_evidence():
    inventory = w.load_inventory()
    assert inventory['file_count'] == 333
    assert inventory['total_bytes'] == 62157003149
    assert len(w.validate_inventory(inventory)) == 333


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


def test_real_prepared_config_rebind(tmp_path):
    inventory = w.load_inventory()
    with ZipFile(w.EVIDENCE) as z:
        for name in z.namelist():
            if name.startswith('data/') and (name.endswith('_accepted.json') or name.endswith('prepared_experiment.yaml')):
                out = tmp_path/name.removeprefix('data/')
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(z.read(name))
    for exp in w.EXPERIMENTS:
        settings, accepted, original = w.load_prepared(exp, inventory, tmp_path, 2, tmp_path/'outputs')
        assert settings['budget']['world_size'] == 2
        assert settings['budget']['target_tokens'] == accepted['plan']['budget']['target_tokens']
        assert 2*settings['training']['micro_batch_size']*settings['training']['gradient_accumulation_steps'] == accepted['plan']['budget']['global_batch_size']
        assert settings['data']['corpus_dir'].startswith(str(tmp_path))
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
