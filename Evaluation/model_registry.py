"""Explicit, per-experiment local assets. Pending candidates cannot be loaded."""
from pathlib import Path
from .protocol import sha,read,CONTEXT
from .chat_template import read_native_template
from .experiments import IDS,profile,profile_sha,sha_value,revision,positive


def asset(path, expected):
    sha_value(expected);p=Path(path).resolve()
    if not p.is_file() or sha(p)!=expected:raise ValueError(f'Asset missing or SHA256 mismatch: {p}')
    return {'path':str(p),'sha256':expected}


def _registry(experiment_id,models,historical=None,provenance=None):
    return {'registry_id':'D_Lite_V_universal_models_v2','experiment_id':experiment_id,'profile_sha256':profile_sha(experiment_id),'models':models,'historical':historical or {},'provenance':provenance}


def build_registry(*,base,sft,tokenizer,reference_base,reference_tokenizer,reference_config,chat=None,chat_sha=None,chat_revision=None,chat_template=None,chat_template_sha=None):
    """Backward-compatible EXP001 binding; all fixed hashes live in its profile."""
    p=profile('exp001');expected=p['expected'];ref=expected['reference_base'];models={}
    for m,path in [('own_base',base),('own_sft',sft)]:
        e=expected[m];models[m]={'kind':'own','stage':'base' if m=='own_base' else 'sft','step':e['step'],'weights':asset(path,e['weights_sha256']),'tokenizer':asset(tokenizer,e['tokenizer_sha256']),'context':p['own_model_config']['context_length'],'model_config':p['own_model_config']}
        if 'dataset_sha256' in e:models[m]['dataset_sha256']=e['dataset_sha256']
    rb={'kind':'reference','family':'minimind','tokenizer':asset(reference_tokenizer,ref['tokenizer_sha256']),'config':asset(reference_config,ref['config_sha256']),'context':p['own_model_config']['context_length'],'layout':ref['layout'],'tokenizer_revision':ref['used_tokenizer_revision'],'repo':ref['weights_repo']}
    models['reference_base']={**rb,'stage':'base','weights':asset(reference_base,ref['weight_sha256']),'revision':ref['weights_revision']}
    if any(x is not None for x in (chat,chat_sha,chat_revision,chat_template,chat_template_sha)):
        if not all((chat,chat_sha,chat_revision,chat_template,chat_template_sha)):raise ValueError('Supply all reference Chat assets together')
        models['reference_chat']={**rb,'stage':'sft','weights':asset(chat,chat_sha),'revision':chat_revision,'template':asset(chat_template,chat_template_sha),'provenance':'operator-supplied reviewed revision/hash; native strict loading required'}
    else:models['reference_chat']={'status':'unavailable','reason':'Exact reference Chat not established'}
    result=_registry('exp001',models,provenance='EXP001 frozen profile and explicit local paths')
    for m in IDS:
        if models[m].get('status')!='unavailable':verify_entry(result,m)
    return result


def registry_experiment(registry):
    eid=registry.get('experiment_id')
    if registry.get('registry_id')!='D_Lite_V_universal_models_v2' or registry.get('profile_sha256')!=profile_sha(eid) or set(registry['models'])!=set(IDS):raise ValueError('Registry/profile identity mismatch')
    return eid


def build_registry_from_manifest(experiment_id,manifest_path):
    """Future formal assets are operator-authorized and hash-locked, not auto-discovered."""
    m=read(manifest_path);p=profile(experiment_id)
    if m.get('experiment_id')!=experiment_id or m.get('status')!='reviewed_formal_assets' or not isinstance(m.get('provenance'),str) or not m['provenance'].strip() or 'REPLACE' in m['provenance']:raise ValueError('Manifest pending: require explicit reviewed formal assets and provenance')
    if set(m['models'])!=set(IDS):raise ValueError('Manifest must explicitly name all four model roles')
    import copy
    models=copy.deepcopy(m['models']);history=copy.deepcopy(m.get('historical',{}))
    if set(history)-{'B09','C09'}:raise ValueError('Unsupported future historical format')
    # Resolve local asset paths at registry creation, never infer from directory names.
    for r in models.values():
        if r.get('status')=='unavailable':continue
        for key in ('weights','tokenizer','config','template'):
            if key in r:r[key]=asset(r[key]['path'],r[key]['sha256'])
        if 'source_dir' in r:r['source_dir']=str(Path(r['source_dir']).resolve())
    for name,item in history.items():history[name]=asset(item['path'],item['sha256'])
    result=_registry(experiment_id,models,history,{'manifest_sha256':sha(manifest_path),'review':m['provenance']})
    for mid in IDS:
        if models[mid].get('status')!='unavailable':verify_entry(result,mid)
    if not any(r.get('status')!='unavailable' for r in models.values()):raise ValueError('No available reviewed assets')
    return result


def verify_entry(registry,model_id):
    if model_id not in IDS:raise ValueError('Unknown model ID')
    r=registry['models'][model_id]
    if r.get('status')=='unavailable':raise ValueError('Reference/model unavailable; no silent substitution')
    eid=registry_experiment(registry);p=profile(eid);stage='base' if model_id.endswith('base') else 'sft';own=model_id.startswith('own')
    if r['stage']!=stage or r['kind']!=('own' if own else 'reference') or positive(r['context'])<CONTEXT:raise ValueError('Model registry role/context mismatch')
    for key in ('weights','tokenizer'):
        asset(r[key]['path'],r[key]['sha256'])
    if own:
        manifest_bound = isinstance(registry.get('provenance'), dict) and 'manifest_sha256' in registry['provenance']
        positive(r['step'])
        if r['model_config']!=p['own_model_config'] or r['context']!=p['own_model_config']['context_length']:raise ValueError('Own architecture/profile mismatch')
        if stage=='sft':
            sha_value(r['dataset_sha256'])
            if manifest_bound and registry['models']['own_base'].get('status')=='unavailable':raise ValueError('SFT requires its own Base parent identity')
        expected = None if manifest_bound else p['expected'].get(model_id)
        if expected and (r['weights']['sha256'],r['tokenizer']['sha256'],r['step'],r.get('dataset_sha256'))!=(expected['weights_sha256'],expected['tokenizer_sha256'],expected['step'],expected.get('dataset_sha256')):raise ValueError('Own asset identity mismatch')
        other=registry['models']['own_sft' if stage=='base' else 'own_base']
        if other.get('status')!='unavailable' and (r['weights']['sha256']==other['weights']['sha256'] or r['tokenizer']['sha256']!=other['tokenizer']['sha256']):raise ValueError('Own Base/SFT identity mismatch')
    else:
        if r['family']!=p['reference_family']:raise ValueError('Reference family mismatch')
        revision(r['revision']);asset(r['config']['path'],r['config']['sha256'])
        if not isinstance(r.get('repo'),str) or not r['repo'].strip():raise ValueError('Reference repository required')
        expected_repo=p['reference_base_repo' if stage=='base' else 'reference_chat_repo']
        if expected_repo and r['repo']!=expected_repo:raise ValueError('Reference repository mismatch')
        for m,other in registry['models'].items():
            if m!=model_id and other.get('status')!='unavailable' and other['weights']['sha256']==r['weights']['sha256']:raise ValueError('Duplicate model weights across roles')
        if eid=='exp001':
            ref=p['expected']['reference_base']
            if (r['tokenizer']['sha256'],r['config']['sha256'],r['layout'],r['tokenizer_revision'],r['context'])!=(ref['tokenizer_sha256'],ref['config_sha256'],ref['layout'],ref['used_tokenizer_revision'],p['own_model_config']['context_length']):raise ValueError('Reference tokenizer/config/layout mismatch')
            if stage=='base' and (r['weights']['sha256'],r['revision'])!=(ref['weight_sha256'],ref['weights_revision']):raise ValueError('Reference Base identity mismatch')
            if stage=='sft':
                if Path(r['weights']['path']).name!='full_sft_768.pth':raise ValueError('Reference Chat weights must be full_sft_768.pth')
                asset(r['template']['path'],r['template']['sha256'])
                read_native_template(r['template']['path'])
        else:
            from .adapters.nanochat import validate_entry
            validate_entry(r,p)
    return r


def verify_own_checkpoint(registry,model_id):
    """Check actual metadata before using an operator-supplied future checkpoint."""
    from Step04_training_pipeline.pipeline05_checkpoint import read_checkpoint
    e=verify_entry(registry,model_id)
    if e['kind']!='own':raise ValueError('Expected own checkpoint')
    c = read_checkpoint(e['weights']['path'])
    if (c.get('global_step'),c.get('tokenizer_sha256'),c.get('model_config'))!=(e['step'],e['tokenizer']['sha256'],e['model_config']):raise ValueError('Checkpoint metadata differs from registry')
    task=c.get('task_identity') or {}
    if e['stage']=='sft':
        parent_stage = task.get('parent_stage')
        base_sha = (task.get('parent_checkpoint_sha256') if parent_stage == 'base'
                    else task.get('parent_base_sha256') if parent_stage == 'mid_training' else None)
        expected = ('sft', 'messages_v1_system_into_user_assistant_end',
                    registry['models']['own_base']['weights']['sha256'], e['dataset_sha256'])
        if (task.get('stage'), task.get('template_version'), base_sha, c.get('dataset_sha256')) != expected:
            raise ValueError('SFT checkpoint task/parent/dataset mismatch')
    elif task.get('stage') != 'base':
        raise ValueError('Base checkpoint task mismatch')
    del c
    return e


def load_adapter(registry,model_id,device):
    entry=verify_entry(registry,model_id)
    import torch
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if entry['kind']=='own':
        verify_own_checkpoint(registry, model_id)
        from .adapters.mymodel import OwnAdapter
        adapter=OwnAdapter(entry,device)
    elif entry['family']=='minimind':
        from .adapters.minimind import MiniMindAdapter
        adapter=MiniMindAdapter(entry,device)
    else:
        from .adapters.nanochat import NanochatAdapter
        adapter=NanochatAdapter(entry,device)
    if any(p.dtype!=torch.float32 for p in adapter.model.parameters()):raise ValueError('Expected FP32 weights')
    return adapter
