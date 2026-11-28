"""Experiment identities are configuration, not mutable global Python state."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
CONFIG_ROOT=ROOT/'Experiment_Settings/evaluation_protocols'
EXPERIMENTS=('exp001','exp002','exp003')
IDS=('own_base','reference_base','own_sft','reference_chat')

def sha_file(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def profile_path(experiment_id):
    if experiment_id not in EXPERIMENTS:raise ValueError('Unknown experiment')
    return CONFIG_ROOT/experiment_id/'evaluation.json'

def profile(experiment_id='exp001'):
    p=read_json(profile_path(experiment_id))
    if p['schema_version']!=1 or p['experiment_id']!=experiment_id:raise ValueError('Experiment profile mismatch')
    if sha_file(ROOT/p['pretraining_config'])!=p['pretraining_config_sha256']:raise ValueError('Candidate model configuration changed; review and version the experiment profile before evaluation')
    import yaml
    if yaml.safe_load((ROOT/p['pretraining_config']).read_text())['model']!=p['own_model_config']:raise ValueError('Profile does not match declared model config')
    return p

def profile_sha(experiment_id):return sha_file(profile_path(experiment_id))

def shared(name):
    if name not in ('standard_mcq','verifiable_chat','inference_benchmark'):raise ValueError('Unknown shared policy')
    return read_json(CONFIG_ROOT/'shared'/f'{name}.json')

def shared_hashes():
    paths=[CONFIG_ROOT/'shared'/f'{n}.json' for n in ('standard_mcq','verifiable_chat','inference_benchmark')]
    paths.append(CONFIG_ROOT/'shared/prompts.jsonl')
    return {str(p.relative_to(ROOT)):sha_file(p) for p in paths}

def sha_value(value):
    if not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdef' for c in value):raise ValueError('Expected SHA256 required')
    return value

def revision(value):
    if not isinstance(value,str) or len(value)!=40 or any(c not in '0123456789abcdef' for c in value):raise ValueError('Expected full source/repository revision')
    return value

def positive(value):
    if type(value) is not int or value<=0:raise ValueError('Positive integer required')
    return value

def model_identity(entry):
    """Path-independent identity for reports; registry file hash still binds exact path layout."""
    return {k:({x:y for x,y in v.items() if x!='path'} if isinstance(v,dict) and 'sha256' in v else v) for k,v in entry.items()}
