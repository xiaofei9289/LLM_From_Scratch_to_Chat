"""Multi-experiment contracts; synthetic metadata and cache doubles, no formal weights."""
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from Evaluation.experiments import profile,profile_sha,CONFIG_ROOT,shared_hashes
from Evaluation.protocol import sha,write_new,read,CONTEXT
from Evaluation.model_registry import asset,build_registry_from_manifest,verify_entry,verify_own_checkpoint,registry_experiment,IDS
from Evaluation.cross_report import cross_report
from Evaluation.adapters.nanochat import NanochatAdapter,SafeTokenizer,validate_entry
from Workflows.Phase_D_Chat_Pipeline import workflow02_c09_d06_joint as joint


def _entry(path):return {'path':str(path),'sha256':sha(path)}


def future_manifest(tmp,eid):
    cfg=profile(eid)['own_model_config'];tok=tmp/'tokenizer.json';tok.write_text('{}')
    b=tmp/'base.pt';s=tmp/'sft.pt';data='d'*64
    torch.save({'format':'gpt_checkpoint_v2','model':{'dummy':torch.zeros(1)},'global_step':100,'model_config':cfg,'tokenizer_sha256':sha(tok),'task_identity':{'stage':'base'}},b)
    torch.save({'format':'gpt_checkpoint_v2','model':{'dummy':torch.ones(1)},'global_step':200,'model_config':cfg,'tokenizer_sha256':sha(tok),'dataset_sha256':data,'task_identity':{'stage':'sft','parent_stage':'base','template_version':'messages_v1_system_into_user_assistant_end','parent_checkpoint_sha256':sha(b)}},s)
    models={m:{'status':'unavailable','reason':'not available'} for m in IDS}
    models['own_base']=dict(kind='own',stage='base',step=100,weights=_entry(b),tokenizer=_entry(tok),context=cfg['context_length'],model_config=cfg)
    models['own_sft']=dict(kind='own',stage='sft',step=200,weights=_entry(s),tokenizer=_entry(tok),context=cfg['context_length'],model_config=cfg,dataset_sha256=data)
    m={'experiment_id':eid,'status':'reviewed_formal_assets','provenance':'TEST SYNTHETIC metadata only','models':models,'historical':{}}
    mp=tmp/'manifest.json';write_new(mp,m);return mp,m


@pytest.mark.parametrize('eid,depth,width,ctx',[('exp001',16,768,512),('exp002',12,768,2048),('exp003',20,1280,2048)])
def test_profiles_match_candidate_architecture(eid,depth,width,ctx):
    p=profile(eid);cfg=p['own_model_config'];assert (cfg['n_layers'],cfg['d_model'],cfg['context_length'])==(depth,width,ctx)
    assert (p['status']=='candidate_unapproved')==(eid!='exp001')
    assert CONTEXT==512


@pytest.mark.parametrize('eid',['exp001','exp002','exp003'])
def test_pending_asset_templates_rejected(eid):
    with pytest.raises(ValueError,match='Manifest pending'):build_registry_from_manifest(eid,CONFIG_ROOT/eid/'assets.template.json')


@pytest.mark.parametrize('eid',['exp001','exp002','exp003'])
def test_generic_registry_and_joint_and_serving(tmp_path,eid):
    mp,m=future_manifest(tmp_path,eid);reg=build_registry_from_manifest(eid,mp)
    assert registry_experiment(reg)==eid;assert verify_own_checkpoint(reg,'own_base')['step']==100;assert verify_own_checkpoint(reg,'own_sft')['step']==200
    p,c=joint.load_protocol(reg);old,oldc=joint.load_protocol()
    context = profile(eid)['own_model_config']['context_length']
    assert p['experiment_id']==eid and p['context_length']==context and p['checkpoint_step']==200 and p['prompts_sha256']==old['prompts_sha256'] and c==oldc
    from Serving.config import ServingConfig
    rp=tmp_path/'registry.json';write_new(rp,reg)
    cfg=ServingConfig.from_registry(rp,['cpu'])
    assert cfg.model_id == ('exp001-sft-104m' if eid == 'exp001' else eid+'-sft')
    assert cfg.context_length == context and cfg.expected_step == 200
    other='exp003' if eid=='exp002' else 'exp002'
    with pytest.raises(ValueError,match='Manifest pending'):build_registry_from_manifest(other,mp)
    reg['experiment_id']=other
    with pytest.raises(ValueError,match='Registry/profile'):verify_entry(reg,'own_base')


def test_exp001_asset_template_registers_new_checkpoints(tmp_path):
    _, reviewed = future_manifest(tmp_path, 'exp001')
    template = read(CONFIG_ROOT/'exp001'/'assets.template.json')
    template.update(status=reviewed['status'], provenance=reviewed['provenance'])
    for role in ('own_base', 'own_sft'):
        entry = reviewed['models'][role]
        row = template['models'][role]
        assert row['model_config'] == entry['model_config']
        row.update({key: entry[key] for key in ('step', 'weights', 'tokenizer')})
        if role == 'own_sft':
            row['dataset_sha256'] = entry['dataset_sha256']
    assets = tmp_path/'reviewed_assets.json'
    write_new(assets, template)
    registry = build_registry_from_manifest('exp001', assets)
    assert verify_own_checkpoint(registry, 'own_sft')['step'] == 200


def test_checkpoint_metadata_must_match_manifest(tmp_path):
    mp,m=future_manifest(tmp_path,'exp002');s=Path(m['models']['own_sft']['weights']['path']);ck=torch.load(s,weights_only=True);ck['task_identity']['parent_checkpoint_sha256']='0'*64;torch.save(ck,s)
    m['models']['own_sft']['weights']=_entry(s);mp.write_text(json.dumps(m));reg=build_registry_from_manifest('exp002',mp)
    with pytest.raises(ValueError,match='parent/dataset'):verify_own_checkpoint(reg,'own_sft')
    s.write_bytes(b'tampered')
    with pytest.raises(ValueError,match='SHA256'):verify_entry(reg,'own_sft')


def test_reference_source_layout_and_depth_checked(tmp_path):
    c=tmp_path/'meta.json';write_new(c,{'model_config':{'sequence_len':2048,'vocab_size':65536,'n_layer':12,'n_head':6,'n_kv_head':6,'n_embd':768}})
    r=dict(config=_entry(c),context=2048,source_dir='/local/trusted/checkout',source_revision='d6d86cb'+'0'*33,revision='1'*40,layout='nanochat_d6d86cb_native',tokenizer_format='tiktoken_json',tokenizer_provenance='TEST')
    assert validate_entry(r,profile('exp002'))['n_layer']==12
    with pytest.raises(ValueError,match='depth'):validate_entry(r,profile('exp003'))
    r['source_revision']='2'*40
    with pytest.raises(ValueError,match='audited'):validate_entry(r,profile('exp002'))


def test_native_template_system_merge_no_mutation():
    t=SafeTokenizer.__new__(SafeTokenizer);t.special={'<|bos|>':256,'<|user_start|>':257,'<|user_end|>':258,'<|assistant_start|>':259,'<|assistant_end|>':260};t.encode=lambda text:list(text.encode())
    m=[{'role':'system','content':'S'},{'role':'user','content':'Q'}];copy=json.loads(json.dumps(m))
    assert t.render(m)==[256,257,*b'S\n\nQ',258,259] and m==copy


def test_native_cache_wrapper_masks_specials_and_stops():
    class FakeCache:
        def __init__(self,**kwargs):self.n=0
    class Fake(torch.nn.Module):
        def __init__(self):
            super().__init__();self.p=torch.nn.Parameter(torch.zeros(1));self.config=SimpleNamespace(n_kv_head=1,n_embd=8,n_head=1,n_layer=1)
        def forward(self,x,kv_cache):
            kv_cache.n+=1;z=torch.zeros((1,x.shape[1],5));z[0,-1,0]=10;z[0,-1,2]=5;z[0,-1,1]=7 if kv_cache.n==2 else 1;return z
    a=NanochatAdapter.__new__(NanochatAdapter);a.model=Fake();a.cache_type=FakeCache;a.context=16;a.eos=1;a.special={0,1};a.bos=0
    assert list(a.stream_ids([0,3],3,False))==[2,2,2]
    assert list(a.stream_ids([0,3],3,True))==[2]
    assert list(a._sample([0,3],3,True))==[2,1]


def _report(tmp,eid,protocol,shared,env):
    d=tmp/eid;d.mkdir();obj={'experiment_id':eid,'no_human_or_llm_judge':True,'quality_threshold':None,'status':'E_PARTIAL_EVIDENCE','protocol_sha256':protocol,'shared_sha256':shared,'comparison':{'standard_environment':env,'engine_environment':None,'standard':{'own_base':{'arc_easy':{'accuracy':.25,'n':100}}},'generation':{'native_chat/own_sft':{'context':512 if eid=='exp001' else 2048,'metrics':{'strict_case_rate':.4,'cases':100}}},'engine':{}}}
    write_new(d/'report.json',obj);(d/'report.md').write_text('Synthetic report\n');(d/'SHA256SUMS.txt').write_text(''.join(f'{sha(d/n)}  {n}\n' for n in ('report.json','report.md')));return d


def test_cross_report_only_compatible_and_tamper(tmp_path):
    a=_report(tmp_path,'exp001','same',{'common':'same'},{'device':'cuda:0'});b=_report(tmp_path,'exp002','different',{'common':'same'},{'device':'cuda:0'})
    r=cross_report([a,b],tmp_path/'cross');assert not r['comparability']['standard_same_frozen_protocol_and_environment'] and r['comparability']['generation_same_shared_data_rules'] and r['missing_experiments']==['exp003'];assert {x['kind'] for x in r['rows']}=={'generation'}
    with pytest.raises(ValueError,match='Duplicate'):cross_report([a,a],tmp_path/'duplicate')
    (a/'report.md').write_text('tampered')
    with pytest.raises(ValueError,match='checksum'):cross_report([a,b],tmp_path/'tampered')
