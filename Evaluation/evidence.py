"""Read historic evidence without extracting or executing archived code."""
import hashlib
import json
import tarfile
from .protocol import ROOT,sha,read

from .experiments import profile
from .experiments import read_json,profile_path
# Compatibility exports for historical tests; runtime validation is per-experiment.
_P=read_json(profile_path('exp001'))['expected']
B09=ROOT/_P['historical']['b09_path']
C09=ROOT/_P['historical']['c09_path']
BASE_SHA=_P['own_base']['weights_sha256']
SFT_SHA=_P['own_sft']['weights_sha256']
TOK_SHA=_P['own_sft']['tokenizer_sha256']
DATA_SHA=_P['own_sft']['dataset_sha256']


def b09_members(path=B09):
    with tarfile.open(path,'r:*') as archive:
        files={}
        for member in archive.getmembers():
            if member.isdir(): continue
            if not member.isfile(): raise ValueError('Unexpected archive entry')
            name=member.name.rsplit('/',1)[-1]
            if name in files: raise ValueError('Duplicate archive name')
            files[name]=archive.extractfile(member).read()
    manifest={}
    for line in files.pop('SHA256SUMS.txt').decode().splitlines():
        hash_,name=line.split(maxsplit=1);manifest[name.strip()]=hash_
    if set(manifest)!=set(files) or any(hashlib.sha256(data).hexdigest()!=manifest[name] for name,data in files.items()): raise ValueError('Historical B09 archive checksum mismatch')
    return files


def historical_evidence(experiment_id="exp001", registry=None):
    if experiment_id!="exp001":
        return future_evidence(experiment_id,registry)
    profile("exp001")
    if sha(B09)!=_P["historical"]["b09_sha256"] or sha(C09)!=_P["historical"]["c09_sha256"]: raise ValueError("Frozen EXP001 historical evidence hash mismatch")
    files=b09_members();b=json.loads(files['B09_result.json']);comparison=json.loads(files['comparison.json']);ref=json.loads(files['reference_identity.json']);c=read(C09)
    if b['checkpoint_sha256']!=BASE_SHA or comparison['reference_identity']['weight_sha256']!=ref['weight_sha256']: raise ValueError('B09 model identity mismatch')
    if (c['checkpoint_sha256'],c['tokenizer_sha256'],c['evaluation_dataset_sha256'],c['checkpoint_step'],c['precision'])!=(SFT_SHA,TOK_SHA,DATA_SHA,_P['own_sft']['step'],'fp32'): raise ValueError('C09 identity mismatch')
    return {'B09':{'archive_sha256':sha(B09),'historical_status':b['status'],'native_validation':b['native_validation'],'common_scored_documents':comparison['common_scored_documents'],'scored_utf8_bytes':comparison['scored_utf8_bytes'],'own_bpb':comparison['own_bpb'],'reference_bpb':comparison['reference_bpb'],'protocol':comparison['bpb_protocol'],'reference_identity':ref},
            'C09':{'file_sha256':sha(C09),**c},'policy':'Original manual-review artefacts retained as historical only, excluded from all metrics/gates; native PPL not cross-comparable.'}


def future_evidence(experiment_id,registry):
    """Import exact same-schema archived B09 and native C09 if locked; no inferred cross-experiment BPB."""
    if registry is None or registry.get('experiment_id')!=experiment_id: raise ValueError('Registry required for historical evidence')
    result={'B09':None,'C09':None,'policy':'Only matching archived per-experiment assets; no cross-experiment native PPL/BPB comparison. No human/LLM judge.'}
    b09=registry.get('historical',{}).get('B09')
    if b09:
        from .model_registry import asset
        import math
        asset(b09['path'],b09['sha256']);files=b09_members(b09['path']);b=json.loads(files['B09_result.json']);comp=json.loads(files['comparison.json']);ref=json.loads(files['reference_identity.json'])
        own=registry['models']['own_base'];reference=registry['models']['reference_base']
        if own.get('status')=='unavailable' or reference.get('status')=='unavailable':raise ValueError('B09 requires both Base identities')
        if (b['checkpoint_sha256'],b['native_validation']['checkpoint_step'])!=(own['weights']['sha256'],own['step']):raise ValueError('Historical Base identity mismatch')
        if (ref['weight_sha256'],ref['tokenizer_sha256'],ref['config_sha256'],ref['weights_revision'])!=(reference['weights']['sha256'],reference['tokenizer']['sha256'],reference['config']['sha256'],reference['revision']) or comp['reference_identity']!=ref:raise ValueError('Historical reference identity mismatch')
        if comp['status']!='AUTOMATED_COMPARISON_COMPLETE' or comp['common_scored_documents']<=0 or comp['scored_utf8_bytes']<=0 or any(not math.isfinite(comp[k]) or comp[k]<0 for k in ('own_bpb','reference_bpb')):raise ValueError('Invalid B09 comparative evidence')
        result['B09']={'archive_sha256':b09['sha256'],'historical_status':b['status'],'native_validation':b['native_validation'],'common_scored_documents':comp['common_scored_documents'],'scored_utf8_bytes':comp['scored_utf8_bytes'],'own_bpb':comp['own_bpb'],'reference_bpb':comp['reference_bpb'],'protocol':comp['bpb_protocol'],'reference_identity':ref}

    entry=registry.get('historical',{}).get('C09')
    if entry:
        from .model_registry import asset
        asset(entry['path'],entry['sha256']);c=read(entry['path']);own=registry['models']['own_sft']
        import math
        if (c['checkpoint_sha256'],c['tokenizer_sha256'],c['checkpoint_step'],c['evaluation_dataset_sha256'],c['precision'])!=(own['weights']['sha256'],own['tokenizer']['sha256'],own['step'],own['dataset_sha256'],'fp32') or c['template_version']!='messages_v1_system_into_user_assistant_end': raise ValueError('Historical C09 identity mismatch')
        if not math.isfinite(c['assistant_loss']) or not math.isfinite(c['assistant_ppl']) or not math.isclose(math.exp(c['assistant_loss']),c['assistant_ppl'],rel_tol=1e-8):raise ValueError('Invalid C09 metric')
        result['C09']={'file_sha256':entry['sha256'],**c}
    return result
