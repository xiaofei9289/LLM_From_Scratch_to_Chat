"""Freeze actual benchmark documents before inference; verify on every standard run."""
import hashlib
import importlib.metadata as md
import json
import random
from pathlib import Path

from .experiments import ROOT,shared,shared_hashes
_STANDARD=shared("standard_mcq")
HARNESS_VERSION=_STANDARD["harness_version"]
TASKS={k:v["cap"] for k,v in _STANDARD["tasks"].items()}
SEED=_STANDARD["seed"]
CONTEXT=_STANDARD["context"]
PROTOCOL_ID=_STANDARD["protocol_id"]


def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def canonical(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def digest(obj): return hashlib.sha256(canonical(obj)).hexdigest()


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def write_new(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as f: json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def versions():
    result={}
    for name in ('lm_eval','transformers','datasets','tokenizers','torch','tiktoken','numpy'):
        try: result[name]=md.version(name)
        except md.PackageNotFoundError: result[name]=None
    return result


def source_hashes():
    paths=(sorted((ROOT/'Evaluation').rglob('*.py'))+sorted((ROOT/'Workflows/Phase_E_Model_Evaluation').glob('*.py'))+sorted(p for d in ROOT.glob('Step*') for p in d.rglob('*.py'))+[ROOT/'Workflows/Phase_D_Chat_Pipeline/workflow02_c09_d06_joint.py'])
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}


def load_tasks():
    if md.version('lm_eval') != HARNESS_VERSION: raise RuntimeError('Install the pinned evaluation environment')
    from lm_eval.tasks import get_task_dict, TaskManager
    tasks=get_task_dict(list(TASKS),TaskManager())
    if set(tasks)!=set(TASKS): raise ValueError('Unexpected task expansion')
    return tasks


def build_manifest(tasks):
    result={}
    for name,cap in TASKS.items():
        task=tasks[name];docs=task.eval_docs
        if task.get_config('output_type')!='multiple_choice' or not len(docs): raise ValueError('Expected nonempty MCQ task')
        indices=sorted(random.Random(SEED).sample(range(len(docs)),min(cap,len(docs))))
        records=[{'index':i,'doc_sha256':digest(docs[i])} for i in indices]
        fields=('dataset_path','dataset_name','test_split','validation_split','doc_to_text','doc_to_choice','doc_to_target','description','target_delimiter','metric_list','metadata')
        cfg={k:task.get_config(k) for k in fields}
        split=cfg['test_split'] if task.has_test_docs() else cfg['validation_split']
        if split!=_STANDARD['tasks'][name]['split']: raise ValueError('Unexpected task split: '+name)
        result[name]={'source_count':len(docs),'split':cfg['test_split'] if task.has_test_docs() else cfg['validation_split'],'dataset_fingerprint':getattr(docs,'_fingerprint',None),'task_config':cfg,'records':records}
    return result


def freeze(output):
    from Workflows.Phase_D_Chat_Pipeline.workflow02_c09_d06_joint import load_protocol
    load_protocol(shared_only=True)
    tasks=load_tasks()
    obj={'protocol_id':PROTOCOL_ID,'harness_version':HARNESS_VERSION,'packages':versions(),
         'seed':SEED,'num_fewshot':0,'context':CONTEXT,'precision':'fp32_tf32_off','input_style':'plain_text_all_models',
         'boundary_policy':'move trailing whitespace; joint encode when stable; explicit separately encoded suffix fallback; preserve targets; left context truncation recorded',
         'tasks':build_manifest(tasks),'shared_sha256':shared_hashes(),'source_sha256':source_hashes(),'diagnostic_protocol_sha256':sha(ROOT/'Experiment_Settings/evaluation_protocols/shared/verifiable_chat.json'),
         'note':'Frozen subset; official task scoring via harness, custom token boundary policy; not full leaderboard. No human or LLM judge.'}
    write_new(output,obj);return obj


def verify(path):
    obj=read(path)
    if obj['protocol_id']!=PROTOCOL_ID or obj['harness_version']!=HARNESS_VERSION or obj['seed']!=SEED or obj['num_fewshot']!=0 or obj['context']!=CONTEXT or obj['input_style']!='plain_text_all_models' or obj['precision']!='fp32_tf32_off': raise ValueError('Protocol settings changed')
    if obj['shared_sha256']!=shared_hashes(): raise ValueError('Shared policy identity changed')
    if obj['packages']!=versions() or obj['source_sha256']!=source_hashes(): raise ValueError('Environment/source identity changed; freeze a new protocol before inference')
    if obj['diagnostic_protocol_sha256']!=sha(ROOT/'Experiment_Settings/evaluation_protocols/shared/verifiable_chat.json'): raise ValueError('Diagnostic protocol changed')
    from Workflows.Phase_D_Chat_Pipeline.workflow02_c09_d06_joint import load_protocol
    load_protocol(shared_only=True)
    tasks=load_tasks()
    if obj['tasks']!=build_manifest(tasks): raise ValueError('Task dataset/config/selected document identity changed')
    return obj,tasks
