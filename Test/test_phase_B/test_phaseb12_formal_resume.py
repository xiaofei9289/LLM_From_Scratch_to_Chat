"""Workflow10：合成文件与真实 Memmap 指纹；不下载、不训练、不冒充正式语料验收。"""
import copy
import json
import zipfile
from pathlib import Path

import pytest
import yaml

from Step02_data.data02_binary_writer import TokenBinWriter
from Step02_data.data03_indexed_corpus import IndexedTokenCorpus
from Step02_data.data04_index_builder import build_and_save_indices
from Step04_training_pipeline.pipeline05_checkpoint import dataset_fingerprint
from Workflows.Phase_B_Base_Model_Scaling import workflow10_resume_formal_preparation as w
from Workflows.Phase_B_Base_Model_Scaling.workflow07_check_cloud_readiness import check_plan


def write(path, text='fixture'):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')
    return path


def accepted(owner, exp, train, held, records, report):
    work = owner/(exp+'_fixture')
    prepared = work/'prepared'
    prepared.mkdir(parents=True)
    tok = write(prepared/'tokenizer.json', json.dumps({'vocab': list(range(32))}))
    digest = w.file_identity(tok)['sha256']
    corpus = prepared/'dataset'
    for split in ('train', 'val'):
        with TokenBinWriter(corpus/split, dtype='uint16', tokenizer_sha256=digest) as writer:
            writer.append_document([i % 32 for i in range(137)])
        build_and_save_indices(IndexedTokenCorpus(corpus/split), corpus/'indices', 8, prefix=split, shuffle=False)
    (corpus/'_SUCCESS').touch()
    (prepared/'_SUCCESS').touch()
    stats = {'train': {'documents':1, 'tokens':137, 'samples':17, 'usable_tokens':136},
             'val': {'documents':1, 'tokens':137, 'samples':17, 'usable_tokens':136},
             'tokenizer_sha256':digest, 'fingerprint_includes_validation':True,
             'dataset_sha256':dataset_fingerprint(corpus, include_validation=True)}
    w.formal.dump(prepared/'dataset_stats.json', stats)
    w.formal.dump(prepared/'corpus_audit.json', dict(train_val_overlap=0, train_benchmark_overlap=0,
        val_benchmark_overlap=0, benchmark_checked=True, splits={'benchmark':{'documents':2,'duplicate_documents':0}},scope='exact hashes'))
    w.formal.dump(prepared/'source_manifest.json', dict(mutable_hf_urls=[],
        resolved_train_files=list(map(str,train)), resolved_val_files=[str(held['validation'])],
        resolved_benchmark_files=[str(held[k]) for k in ('calibration','test')],
        files=[w.file_identity(p) for p in [*train,*held.values()]]))
    selected = {'tokenizer':w.file_identity(tok), 'vocab_size':32}
    w.formal.dump(work/'tokenizer_trials.json', {'selected':selected})
    settings = dict(experiment_name='tiny', model=dict(vocab_size=32, context_length=8,
        d_model=32,n_layers=1,n_heads=4,n_kv_heads=2,d_ff=64),
        parallelism=dict(dp_strategy='ddp',tp_size=1,pp_size=1),
        training=dict(device='cpu',precision='fp32',micro_batch_size=2,gradient_accumulation_steps=2,
            max_steps=None,warmup_steps=None,checkpoint_interval=1,eval_interval=1,eval_batches=1,log_interval=1),
        budget=dict(world_size=4,target_tokens=129,warmup_ratio=.05),
        data=dict(corpus_dir=str(corpus),tokenizer_path=str(tok)),output=dict(root_dir=str(owner)))
    cfg = write(prepared/'prepared_experiment.yaml',yaml.safe_dump(settings))
    input_yaml = write(work/'input.yaml',yaml.safe_dump(settings))
    evidence = [w.file_identity(p) for p in [report,work/'tokenizer_trials.json',input_yaml,cfg,
                prepared/'dataset_stats.json',prepared/'corpus_audit.json',prepared/'source_manifest.json']]
    result = dict(experiment=exp, prepared_dir=str(prepared),prepared_config=str(cfg),raw_records=records,
                  plan=check_plan(cfg,4),stats=stats,selected_tokenizer=selected,evidence=evidence,formal_training_frozen=False)
    w.formal.dump(owner/f'{exp}_accepted.json',result)
    return result


@pytest.fixture
def migration(tmp_path, monkeypatch):
    root=tmp_path/'root'; old=root/'formal_preparation/formal_v001'; new=old.parent/'formal_v002'
    old.mkdir(parents=True); records=[]; raw={}
    names=['pretrain_hq.jsonl', *[f'shard_{i:05d}.parquet' for i in range(240)], *w.formal.EVAL.values()]
    for name in names:
        p=write(root/'raw'/name, name); raw[name]=p
        repo,rev=w.formal.REPOS['mini' if name=='pretrain_hq.jsonl' else 'fine']
        role='unsplit' if name=='pretrain_hq.jsonl' else next((k for k,v in w.formal.EVAL.items() if v==name),'train')
        records.append(dict(source=f'hf://datasets/{repo}@{rev}/{name}',candidate_role=role,**w.file_identity(p)))
    manifest=root/'reports/raw_corpus_exp003_verified.json'; manifest.parent.mkdir()
    w.formal.dump(manifest,{'files':records})
    train=[raw[f'shard_{i:05d}.parquet'] for i in range(240)]
    mini=[write(old/'mini_split/train.jsonl','mini')]
    mini_held={s:write(old/'mini_split'/f'{s}.jsonl',s) for s in w.formal.EVAL}
    held={s:write(old/'fine_split'/f'{s}.jsonl',s) for s in w.formal.EVAL}
    mini_report=old/'mini_split/split_report.json'; fine_report=old/'fine_split/split_report.json'
    w.formal.dump(mini_report,dict(seed=42,ratios=[.99,.005,.0025,.0025],files={s:w.file_identity(p) for s,p in {'train':mini[0],**mini_held}.items()}))
    w.formal.dump(fine_report,dict(train=[{'path':str(p)} for p in train],files={s:w.file_identity(p) for s,p in held.items()}))
    fine_records=[r for r in records if r['candidate_role']!='unsplit']
    accepted(old,'EXP001',mini,mini_held,[records[0]],mini_report)
    accepted(old,'EXP002',train[:80],held,fine_records,fine_report)
    w.formal.dump(old/'policy.json',dict(seed=42,mini_budgets=[5000000,10000000],fine_budgets=[10000000,20000000],templates=w.templates()))
    monkeypatch.setattr(w,'LEGACY_ANCHORS',{p.name:w.file_identity(p)['sha256'] for p in [manifest,old/'policy.json',old/'EXP001_accepted.json',old/'EXP002_accepted.json']})
    calls=[]
    def prepare(root_arg, run, exp, paths, evals, rs, report, budgets, **opts):
        calls.append((exp,len(paths),opts))
        assert root_arg==root and paths==train and evals==held and rs==fine_records and report==fine_report
        assert budgets==[10000000,20000000]
        return accepted(run,exp,paths,evals,rs,report)
    monkeypatch.setattr(w.formal,'prepare_one',prepare)
    options=dict(audit_workers=7,encoding_workers=7,encoding_threads=8,sampling_workers=8,shard_cache_dir=new/'shard_cache')
    return root,old,new,options,calls


def snapshot(path):
    return {str(p.relative_to(path)):p.read_bytes() for p in path.rglob('*') if p.is_file()}


def test_check_only_and_resume_idempotent(migration):
    root,old,new,opts,calls=migration; before=snapshot(old)
    w.resume(root,new,opts,check_only=True)
    assert not new.exists() and not calls
    w.resume(root,new,opts)
    assert calls==[('EXP003',240,opts)]
    assert snapshot(old)==before
    result=w.formal.read(new/'final_summary.json')
    assert set(result)=={'EXP001','EXP002','EXP003'}
    assert result['EXP001']==w.formal.read(old/'EXP001_accepted.json')
    assert result['EXP002']==w.formal.read(old/'EXP002_accepted.json')
    with zipfile.ZipFile(new/'tokenizers_and_reports.zip') as z:
        assert z.testzip() is None and 'migration_report.json' in z.namelist()
        assert 'EXP003/tokenizer.json' in z.namelist()
    w.resume(root,new,opts)
    assert len(calls)==1 and snapshot(old)==before


@pytest.mark.parametrize('which,pattern', [('anchor','旧证据'),('raw','Invalid raw file identity'),
    ('heldout','文件身份'),('dataset','fingerprint mismatch')])
def test_changed_legacy_rejected(migration,which,pattern):
    root,old,new,opts,calls=migration
    if which=='anchor':
        p=old/'EXP002_accepted.json'; p.write_bytes(p.read_bytes()+b' ')
    elif which=='raw':
        p=root/'raw/shard_00239.parquet'; p.write_bytes(b'changed')
    elif which=='heldout':
        p=old/'fine_split/test.jsonl'; p.write_bytes(b'changed')
    else:
        p=old/'EXP002_fixture/prepared/dataset/train.bin'; p.write_bytes(b'changed')
    with pytest.raises(ValueError, match=pattern): w.resume(root,new,opts)
    assert not new.exists() and not calls


def test_policy_mismatch_rejected(migration):
    root,old,new,opts,calls=migration
    w.resume(root,new,opts)
    with pytest.raises(ValueError, match='Policy'):
        w.resume(root,new,{**opts,'encoding_threads':4})
    assert len(calls)==1


def test_failure_does_not_publish_summary(migration,monkeypatch):
    root,old,new,opts,calls=migration; before=snapshot(old)
    prepare=w.formal.prepare_one
    def fail(*args,**kw): raise RuntimeError('injected')
    monkeypatch.setattr(w.formal,'prepare_one',fail)
    with pytest.raises(RuntimeError,match='injected'): w.resume(root,new,opts)
    assert not (new/'final_summary.json').exists() and not (new/'EXP003_accepted.json').exists()
    assert snapshot(old)==before
    monkeypatch.setattr(w.formal,'prepare_one',prepare)
    w.resume(root,new,opts)
    assert (new/'final_summary.json').is_file() and len(calls)==1


def test_changed_inherited_marker_rejected(migration):
    root,old,new,opts,calls=migration
    w.resume(root,new,opts)
    marker=new/'EXP001_accepted.json'; result=w.formal.read(marker)
    result['experiment']='wrong'; w.formal.dump(marker,result)
    with pytest.raises(ValueError,match='继承标记'): w.resume(root,new,opts)
    assert len(calls)==1
