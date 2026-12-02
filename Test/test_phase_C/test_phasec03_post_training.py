"""Regression of generic stage transitions, objective masks and real tiny training."""
from dataclasses import replace
from pathlib import Path
import hashlib
import json
import pytest
import torch
from Test.test_phase_C.test_phasec01_sft import ByteTokenizer, tiny_model, config, messages, write_jsonl, assert_tree_equal
from Step04_training_pipeline.pipeline03_optimizer import build_optimizers
from Step04_training_pipeline.pipeline05_checkpoint import base_task, read_parent_checkpoint, save_checkpoint
from Step06_post_training.post02_chat_template import TEMPLATE_VERSION, render_conversation
from Step06_post_training.post03_sft_data import (open_sft_writers, finalize_sft_data, prepare_sft_data, verify_post_training_data, sha256_file)
from Step06_post_training.post06_sft_train import run_post_training


@pytest.fixture
def assets(tmp_path):
    tok = ByteTokenizer()
    parent = tmp_path/'base.pt'
    raw = tiny_model(265, 32)
    cfg = config(max_steps=3)
    save_checkpoint(parent, raw, build_optimizers(raw, cfg, adamw_only=True), 3, cfg, 'base', tok.fingerprint)
    mid = tmp_path/'mid_data'; sft = tmp_path/'sft_data'
    with open_sft_writers(mid, tok, 32) as writers:
        for split, questions in [('train', ['A', 'B', 'C']), ('val', ['D'])]:
            for question in questions:
                ids, _ = render_conversation(tok, messages(question, 'answer'))
                writers[split].append(ids, [0]+[1]*(len(ids)-1))
    finalize_sft_data(mid, tok, 32, writers, dict(train='a', val='b'), stage='mid_training')
    train,val=tmp_path/'train.jsonl',tmp_path/'val.jsonl'
    write_jsonl(train,[messages('E','F'),messages('G','HI'),messages('J','K')]); write_jsonl(val,[messages('L','M')])
    prepare_sft_data(train,val,sft,tok,32)
    return tok, parent, mid, sft


def test_objectives(assets):
    tok, _, mid, sft = assets
    for root, stage in [(mid,'mid_training'),(sft,'sft')]:
        pin=sha256_file(root/'manifest.json')
        assert verify_post_training_data(root,tok,32,stage=stage,expected_sha256=pin)==pin
        with pytest.raises(ValueError,match='identity/config mismatch'):
            verify_post_training_data(root,tok,32,stage='sft' if stage=='mid_training' else 'mid_training',expected_sha256=pin)
        with pytest.raises(ValueError,match='SHA256'):
            verify_post_training_data(root,tok,32,stage=stage,expected_sha256='0'*64)


def test_packed_boundary(tmp_path):
    tok=ByteTokenizer(); root=tmp_path/'packed'
    # first block starts BOS; next block starts on overlap and includes a new BOS.
    with open_sft_writers(root,tok,4) as writers:
        for split in ('train','val'):
            writers[split].append([256,10,11,12,13],[0,1,1,1,1])
            writers[split].append([13,14,256,15],[0,1,0,1])
    finalize_sft_data(root,tok,4,writers,dict(train='a',val='b'), stage='mid_training')
    h=sha256_file(root/'manifest.json')
    assert verify_post_training_data(root,tok,4,stage='mid_training',expected_sha256=h)==h
    with pytest.raises(ValueError,match='identity/config mismatch'):
        verify_post_training_data(root,tok,4,stage='sft',expected_sha256=h)


def test_two_stage_train_and_resume(tmp_path, assets):
    tok, base, mid, sft=assets; base_h=sha256_file(base); mid_h=sha256_file(mid/'manifest.json'); sft_h=sha256_file(sft/'manifest.json')
    cfg=config(max_steps=3,checkpoint_dir=str(tmp_path/'mid_run'))
    kw=dict(stage='mid_training',parent_stage='base',scope='pilot',parent_sha256=base_h,parent_steps=3,dataset_sha256=mid_h,tokenizer=tok)
    assert run_post_training(base,mid,cfg,**kw)==3
    mid_ck=Path(cfg.checkpoint_dir)/'checkpoint_step_3.pt'; mid_ck_h=sha256_file(mid_ck)
    c=torch.load(mid_ck,weights_only=True); assert c['task_identity']['stage']=='mid_training'
    assert c['task_identity']['parent_checkpoint_sha256']==base_h
    mid_split=replace(cfg,checkpoint_dir=str(tmp_path/'mid_split'))
    assert run_post_training(base,mid,mid_split,stop_after_step=1,**kw)==1
    assert run_post_training(base,mid,mid_split,resume_path=Path(mid_split.checkpoint_dir)/'checkpoint_step_1.pt',**kw)==3
    d=torch.load(Path(mid_split.checkpoint_dir)/'checkpoint_step_3.pt',weights_only=True)
    for k in ('model','optimizers','task_identity','rank_rng_states'): assert_tree_equal(c[k],d[k])
    kw=dict(stage='sft',parent_stage='mid_training',scope='pilot',parent_sha256=mid_ck_h,parent_steps=3,dataset_sha256=sft_h,parent_dataset_sha256=mid_h,parent_base_sha256=base_h,tokenizer=tok)
    full=replace(cfg,checkpoint_dir=str(tmp_path/'sft_run')); split=replace(cfg,checkpoint_dir=str(tmp_path/'sft_split'))
    assert run_post_training(mid_ck,sft,full,**kw)==3
    assert run_post_training(mid_ck,sft,split,stop_after_step=1,**kw)==1
    assert run_post_training(mid_ck,sft,split,resume_path=Path(split.checkpoint_dir)/'checkpoint_step_1.pt',**kw)==3
    a=torch.load(Path(full.checkpoint_dir)/'checkpoint_step_3.pt',weights_only=True); b=torch.load(Path(split.checkpoint_dir)/'checkpoint_step_3.pt',weights_only=True)
    assert a['task_identity']['parent_checkpoint_sha256']==mid_ck_h
    assert a['task_identity']['parent_stage']=='mid_training'
    for k in ('model','optimizers','task_identity','rank_rng_states'): assert_tree_equal(a[k],b[k])
    assert sha256_file(base)==base_h and sha256_file(mid_ck)==mid_ck_h


def test_explicit_base_to_sft(tmp_path,assets):
    tok,base,_,sft=assets
    assert run_post_training(base,sft,config(checkpoint_dir=str(tmp_path/'direct')),stage='sft',parent_stage='base',scope='pilot',parent_sha256=sha256_file(base),parent_steps=3,dataset_sha256=sha256_file(sft/'manifest.json'),tokenizer=tok)==3


@pytest.mark.parametrize('change', ['scope','objective','stage','base','dataset','template','step','budget','tokenizer','sha'])
def test_bad_parent(tmp_path,assets,change):
    tok,base,mid,_=assets
    ck=torch.load(base,weights_only=True); bh=sha256_file(base); dh=sha256_file(mid/'manifest.json')
    ck.update(task_identity=dict(stage='mid_training',scope='pilot',objective='all_nonpadding_next_token_except_bos',parent_checkpoint_sha256=bh,template_version=TEMPLATE_VERSION),dataset_sha256=dh)
    key={'scope':'scope','objective':'objective','stage':'stage','base':'parent_checkpoint_sha256','template':'template_version'}.get(change)
    if key: ck['task_identity'][key]='bad'
    if change=='dataset': ck['dataset_sha256']='bad'
    if change=='step': ck['global_step']=2
    if change=='budget': ck['training_config']['max_steps']=4
    if change=='tokenizer': ck['tokenizer_sha256']='bad'
    path=tmp_path/'mid.pt';torch.save(ck,path)
    kw=dict(parent_stage='mid_training',scope='pilot',expected_sha256=sha256_file(path),expected_steps=3,expected_dataset_sha256=dh,expected_base_sha256=bh,template_version=TEMPLATE_VERSION)
    if change=='sha': kw['expected_sha256']='0'*64
    with pytest.raises(ValueError): read_parent_checkpoint(path,tok.fingerprint,**kw)


def test_generic_packing_readback(tmp_path, assets):
    from Step06_post_training.post09_mid_packing import pack_mid_dataset
    tok, _, mid, _ = assets
    out=tmp_path/'packed_output'; h=sha256_file(mid/'manifest.json')
    receipt=pack_mid_dataset(mid,out,tok,32,expected_sha256=h,seed=123)
    assert receipt['packed_manifest_sha256']==sha256_file(out/'manifest.json')
    assert all(v['readback_pass'] for v in receipt['splits'].values())
    assert sha256_file(mid/'manifest.json')==h
    with pytest.raises(FileExistsError):pack_mid_dataset(mid,out,tok,32,expected_sha256=h)


def test_rejects_unfinished_or_wrong_scope_base(tmp_path, assets):
    tok, base, _, _ = assets
    with pytest.raises(ValueError, match="scope"):
        read_parent_checkpoint(base, tok.fingerprint, parent_stage="base", scope="formal")

    state = torch.load(base, weights_only=True)
    state["global_step"] -= 1
    paused = tmp_path / "paused.pt"
    torch.save(state, paused)
    with pytest.raises(ValueError, match="completed"):
        read_parent_checkpoint(paused, tok.fingerprint, parent_stage="base", scope="pilot")


def test_rejects_objective_change_with_updated_manifest(assets):
    tok, _, _, sft = assets
    mask_path = sft / "train.mask.bin"
    mask = bytearray(mask_path.read_bytes())
    mask[2], mask[5] = mask[5], mask[2]
    mask_path.write_bytes(mask)
    manifest_path = sft / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["files"][mask_path.name] = sha256_file(mask_path)
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Objective mask mismatch"):
        verify_post_training_data(sft, tok, 32, stage="sft", expected_sha256=sha256_file(manifest_path))
