#!/usr/bin/env python3
"""EXP002 pre-report offline evaluation. Run with the frozen evaluation Python.
No training, installation, network download, pickle execution, or source modification.
Run: python -I -B -u EXP002_Pre_Report_All_In_One.py --idle-confirmed
Re-run the same command to resume completed, hash-verified stages.
"""
import argparse
import base64
import collections
import datetime
import fcntl
import hashlib
import importlib.util
import importlib.metadata
import io
import json
import math
import os
import pickletools
import random
import shutil
import statistics
import subprocess
import sys
import tarfile
import time
import traceback
from pathlib import Path

DATA = Path('/root/rivermind-data')
BASE = DATA / 'experiments/exp002_evaluation/run_20261201T132458Z'
EVID = DATA / 'readiness/EXP002_2bc8f29/formal_launch/launch_20261201T043541_826878Z'
SOURCE = EVID / 'source'
REF = DATA / 'reference_models/EXP002_nanochat_d12/acquire_20261201T140237_115111Z'
NATIVE = REF / 'nanochat_source'
REMOTE = REF / 'remote'
PY = DATA / 'cloud_acceptance/Stage07_e134f42c611e69eb/run_20261201T011327_161317Z/venvs/eval/bin/python'
SNAPSHOT = DATA / 'readiness/EXP002_upload_20261201T031919Z/LLM_From_Scratch_to_Chat_20261201_105851.zip'
SNAPSHOT_SHA = 'bad6531a729930724f774b11b2e3139d9874344ca9161a5e004b85082cf25e85'
VAL = DATA / 'llm_experiments/formal_preparation/formal_v001/fineweb_split_zsd7fnpd/validation.jsonl'
OUT = DATA / 'experiments/exp002_evaluation/EXP002_pre_report_all_in_one_v1'
REV = '384fdf0cf99615721b29d42be03f93c9f869c515'
COMMIT = 'd6d86cbf4c0bcc1de5bbab28cae1f98038d0362a'
TREE = '2bb55bacbf9418116feb861d9505bb225a5b4270'
ARCHIVE_SHA = '2918627232bbb0f9a0560d3e8ca92c3f2520c8e5aa35af5ce791501dd893ec4a'
OLD = {
 'pretrain_acceptance.json':'26ca5fc3c1c6f8742af51000b5577f1d75fc2420c031f7acff61e963624067f9',
 'assets.json':'0e3d643125ead811f682bfc3579b7b9aa0ff3b1361dc75db524232d125b0fc90',
 'protocol.json':'52589b7a76b24c2d3a1a0f30c29e6d2d3378bf699f819da94e4ee61404c2279e',
 'registry.json':'2ed51febf6a7d4501e8c5a0c88d147cbe899a9b61f2d7316b674ce549885cbfd',
 'own_base_standard.json':'696041a8df8ac4173f32e8697e87ad3a044472049687affef8b225fceb74e04d',
 'E01.log':'cbbef43e399d316fc94f2907df57aff0a53fc1c2697482834d7a70b568161c87',
 'E02.log':'cf2c44bf19cab472dff4367f9f4b41a5cf1103c0598c5e220cfe3eb7a59ad193',
 'E03.log':'fe5bc89d1310b09918a857503556e042834abfe79b415cb49ee4b992321f8aa9',
}
ASSETS = {
 'README.md':(4626,'01bf6b5e359aa290bd1067514cbc00dd7c059456099f3e8905f22502daac104c'),
 'base_checkpoints/d12/model_007080.pt':(641758869,'c2a2a92d4d42f494ee14edfadc5c2c3cc7c38eac79fe2be2316ddc12398b41e9'),
 'base_checkpoints/d12/meta_007080.json':(774,'53e1f772c764c05392d66ead7d62a34ffdfb852d4cbb7a83435f031da7e8f9d6'),
 'tokenizer/tokenizer.pkl':(846208,'4c060565a46fe83b49d99005acba796f2a630daa7970eb49f7513b89f9fb40e0'),
 'tokenizer/token_bytes.pt':(263721,'ae39c27aae519d14071efc95f9a558ba0b7ede47e7d83ad4f198422b44c5f70e'),
 'course_patch.diff':(1544,'75997b70874d161d40aecde085fe5ba87a13ba51da589961b76578e6adc7ecf8'),
}
MODEL = 'base_checkpoints/d12/model_007080.pt'
CONFIG = 'base_checkpoints/d12/meta_007080.json'
PKL = 'tokenizer/tokenizer.pkl'
TOK = OUT/'02_tokenizer/tokenizer.json'
REG = OUT/'03_registry/registry.json'
MID = ('own_base','reference_base')
STAGES = ('01_preflight','02_tokenizer','03_registry','04_reference_standard','05_ceval_own','06_ceval_reference','07_bpb_corpus','08_bpb_own','09_bpb_reference','10_inference_own','11_inference_reference','12_audit')
LETTERS = 'ABCD'
DOC_CAP = 256
CHAR_CAP = 1024
SEED = 42

def need(ok, msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,obj):
    p=Path(p); tmp=p.with_name(p.name+'.tmp')
    with tmp.open('w',encoding='utf-8') as f: json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False); f.write('\n')
    tmp.replace(p)
def utc(): return datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
def log(*args): print(*args,flush=True)
def git(*args):
    return subprocess.check_output(['git','-c','core.hooksPath=/dev/null','-C',str(NATIVE),*map(str,args)],text=True).strip()
def checked(p,h):
    need(p.is_file() and sha(p)==h,f'Hash mismatch: {p}')
def environment():
    for k in ('PYTHONPATH','PYTHONHOME','RANK','LOCAL_RANK','WORLD_SIZE','MASTER_ADDR','MASTER_PORT','HF_TOKEN','HUGGING_FACE_HUB_TOKEN'):
        os.environ.pop(k,None)
    os.environ.update(PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',HF_HOME=str(DATA/'hf_evaluation_cache'),HF_DATASETS_CACHE=str(DATA/'hf_evaluation_cache/datasets'),HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',HF_HUB_DISABLE_IMPLICIT_TOKEN='1',TOKENIZERS_PARALLELISM='false',CUDA_VISIBLE_DEVICES='0',NVIDIA_TF32_OVERRIDE='0',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',TORCH_FORCE_WEIGHTS_ONLY_LOAD='1')
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(SOURCE)); os.chdir(SOURCE)
def gpu_idle():
    p=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
    need(not p,'GPU compute processes present: '+p)
    return subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.total,driver_version','--format=csv,noheader'],text=True).strip()
def source_check():
    need(git('rev-parse','HEAD')==COMMIT and git('rev-parse','HEAD^{tree}')==TREE,'Native source identity mismatch')
    need(not git('status','--porcelain','--untracked-files=all'),'Native checkout not clean')
    tracked=set(git('ls-files','nanochat').splitlines())
    for p in (NATIVE/'nanochat').rglob('*.py'):
        need(not p.is_symlink() and str(p.relative_to(NATIVE)) in tracked,'Unexpected native Python: '+str(p))
    # Independently verify each tracked blob against the pinned tree, including ignored changes.
    for line in git('ls-tree','-r',COMMIT).splitlines():
        meta,rel=line.split('\t',1); mode,kind,h=meta.split(); p=NATIVE/rel
        need(kind=='blob' and mode in ('100644','100755') and p.is_file() and not p.is_symlink(),'Unexpected source entry: '+rel)
        raw=p.read_bytes(); need(hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()==h,'Native blob mismatch: '+rel)
def original_check():
    checked(Path(str(BASE)+'.tar.gz'),ARCHIVE_SHA)
    for n,h in OLD.items(): checked(BASE/n,h)
    checked(SNAPSHOT,SNAPSHOT_SHA)
    p=read(BASE/'protocol.json');need(len(p['source_sha256'])==100,'Unexpected protocol source count')
    for rel,h in p['shared_sha256'].items():
        path=(SOURCE/rel).resolve();need(path.is_relative_to(SOURCE.resolve()),'Unsafe shared policy path');checked(path,h)
    checked(SOURCE/'Experiment_Settings/evaluation_protocols/exp002/evaluation.json',read(BASE/'registry.json')['profile_sha256'])
    profile=read(SOURCE/'Experiment_Settings/evaluation_protocols/exp002/evaluation.json');checked(SOURCE/profile['pretraining_config'],profile['pretraining_config_sha256'])
    for name,expected in p['packages'].items():
        try: actual=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: actual=None
        need(actual==expected,f'Frozen package mismatch: {name} {actual} != {expected}')
    frozen_cfg=EVID/'EXP002_formal_frozen.yaml'
    checked(frozen_cfg,read(EVID/'freeze_receipt.json')['candidate_sha256'])
    for rel,h in p['source_sha256'].items():
        path=(SOURCE/rel).resolve();need(path.is_relative_to(SOURCE.resolve()),'Unsafe source path');checked(path,h)
    for k in ('weights','tokenizer'):
        a=read(BASE/'assets.json')['models']['own_base'][k];checked(Path(a['path']),a['sha256'])
    source_check()
    meta=read(REF/'official_metadata.json');need(meta['sha']==REV,'Reference revision mismatch')
    items={i['rfilename']:i for i in meta['siblings']}
    for n,(size,h) in ASSETS.items():
        p=REMOTE/n;checked(p,h);need(p.stat().st_size==size and items[n]['size']==size,'Size mismatch: '+n)
        if items[n].get('lfs'):need(items[n]['lfs']['sha256']==h,'LFS mismatch: '+n)
        else:
            raw=p.read_bytes();blob=hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()
            need(blob==(items[n].get('blobId') or items[n].get('blob_id')),'Git blob mismatch: '+n)
    cfg=read(REMOTE/CONFIG);need(cfg['step']==7080 and cfg['model_config']==dict(sequence_len=2048,vocab_size=65536,n_layer=12,n_head=6,n_kv_head=6,n_embd=768),'Native config mismatch')
    need(VAL.is_file() and VAL.stat().st_size>0,'Missing exact FineWeb validation JSONL: '+str(VAL))
    return {'script_sha256':sha(Path(__file__).resolve()),'original_archive_sha256':ARCHIVE_SHA,'source_hashes':100,'snapshot_sha256':SNAPSHOT_SHA,'frozen_config_sha256':sha(frozen_cfg),'packages':read(BASE/'protocol.json')['packages'],'source_commit':COMMIT,'source_tree':TREE,'reference_revision':REV,'reference_assets':{n:h for n,(_,h) in ASSETS.items()},'metadata_sha256':sha(REF/'official_metadata.json'),'validation_path':str(VAL),'validation_sha256':sha(VAL),'gpu_inventory':gpu_idle(),'formal_sft_authorized':False,'backup_verified':False}

def extract_pickle(raw):
    """Parse this exact pickle's literal grammar. Never execute pickle bytecode."""
    stream=io.BytesIO(raw); ops=list(pickletools.genops(stream));need(not stream.read(),'Trailing pickle data')
    counts=collections.Counter(o.name for o,_,_ in ops)
    expected={'PROTO':1,'FRAME':13,'SHORT_BINUNICODE':17,'MEMOIZE':65549,'STACK_GLOBAL':1,'EMPTY_TUPLE':1,'NEWOBJ':1,'EMPTY_DICT':3,'MARK':68,'SHORT_BINBYTES':65527,'BININT1':256,'BININT2':65280,'SETITEMS':68,'BUILD':1,'STOP':1}
    need(counts==expected,'Unexpected pickle opcode profile')
    toks=[(o.name,a) for o,a,_ in ops if o.name not in ('FRAME','MEMOIZE')]
    header=[('PROTO',4),('SHORT_BINUNICODE','tiktoken.core'),('SHORT_BINUNICODE','Encoding'),('STACK_GLOBAL',None),('EMPTY_TUPLE',None),('NEWOBJ',None)]
    need(toks[:6]==header and toks[-2:]==[('BUILD',None),('STOP',None)],'Unexpected pickle class/envelope')
    i=6
    def val(depth=0):
        nonlocal i
        need(depth<=2,'Unexpected nested pickle structure');o,a=toks[i];i+=1
        if o in ('SHORT_BINUNICODE','SHORT_BINBYTES','BININT1','BININT2'):return a
        need(o=='EMPTY_DICT','Unexpected literal opcode: '+o);d={}
        while toks[i][0]=='MARK':
            i+=1
            while toks[i][0]!='SETITEMS':
                k=val(depth+1);v=val(depth+1);need(type(k) in (str,bytes,int) and k not in d,'Invalid/duplicate key');d[k]=v
            i+=1
        return d
    state=val();need(i==len(toks)-2 and set(state)=={'name','pat_str','mergeable_ranks','special_tokens'},'Unexpected state fields')
    r=state['mergeable_ranks'];s=state['special_tokens'];need(state['name']=='rustbpe' and isinstance(state['pat_str'],str) and state['pat_str'],'Invalid encoding metadata')
    need(len(r)==65527 and len(s)==9 and all(type(k) is bytes and k and type(v) is int for k,v in r.items()) and all(type(k) is str and k and type(v) is int for k,v in s.items()),'Invalid vocab')
    need(sorted([*r.values(),*s.values()])==list(range(65536)) and all(bytes([b]) in r for b in range(256)),'Invalid full token ID mapping')
    return state

def native_import_guard():
    """Optional fail-on-use import placeholder for unused training-only rustbpe.
    Only activated if absent; verify pinned source uses rustbpe solely inside train_from_iterator.
    No fake tokenizer or model implementation, no source edits, no installed module changes.
    """
    import ast,types,importlib.machinery
    if 'rustbpe' in sys.modules and getattr(sys.modules['rustbpe'],'__spec__',None) is not None and sys.modules['rustbpe'].__spec__.loader is None:return 'training_only_fail_on_use_guard'
    if importlib.util.find_spec('rustbpe') is not None:return 'installed_rustbpe'
    tree=ast.parse((NATIVE/'nanochat/tokenizer.py').read_text())
    uses=[n for n in ast.walk(tree) if isinstance(n,ast.Name) and n.id=='rustbpe']
    funcs=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='train_from_iterator']
    permitted={id(n) for f in funcs for n in ast.walk(f)}
    need(uses and all(id(n) in permitted for n in uses),'rustbpe is used outside training; offline dependency required')
    # No callable attributes: any actual training use must fail.
    module=types.ModuleType('rustbpe');module.__spec__=importlib.machinery.ModuleSpec('rustbpe',loader=None)
    def unavailable(name):
        if name.startswith('__'):raise AttributeError(name)
        raise RuntimeError('rustbpe training is unavailable and prohibited in this evaluation')
    module.__getattr__=unavailable;sys.modules['rustbpe']=module
    log('RUSTBPE_TRAINING_ONLY_IMPORT_GUARD_ACTIVE');return 'training_only_fail_on_use_guard'

def setup_native():
    source_check();return native_import_guard()
def stage_tokenizer(d):
    import tiktoken,torch
    from Evaluation.adapters.nanochat import SafeTokenizer
    checked(REMOTE/PKL,ASSETS[PKL][1]);state=extract_pickle((REMOTE/PKL).read_bytes())
    r=state['mergeable_ranks'];s=state['special_tokens']
    enc=tiktoken.Encoding(**state,explicit_n_vocab=65536)
    payload={'name':state['name'],'pat_str':state['pat_str'],'mergeable_ranks':[[base64.b64encode(k).decode('ascii'),v] for k,v in sorted(r.items(),key=lambda kv:kv[1])],'special_tokens':s}
    write(d/'tokenizer.json',payload)
    safe=SafeTokenizer(d/'tokenizer.json','tiktoken_json');need(safe.vocab==65536,'Adapter vocab mismatch')
    for k,v in r.items():need(safe.impl.decode_single_token_bytes(v)==k and safe.impl.encode_single_token(k)==v,'Rank mismatch')
    for k,v in s.items():need(safe.impl.encode_single_token(k)==v and safe.decode([v])==k,'Special token mismatch')
    guard=setup_native();sys.path.insert(0,str(NATIVE))
    try:from nanochat.tokenizer import RustBPETokenizer,SPECIAL_TOKENS,SPLIT_PATTERN
    finally:sys.path.remove(str(NATIVE))
    need(list(s)==list(SPECIAL_TOKENS) or set(s)==set(SPECIAL_TOKENS),'Special marker mismatch');need(state['pat_str']==SPLIT_PATTERN,'Native regex mismatch')
    native=RustBPETokenizer(enc,'<|bos|>');need(native.get_vocab_size()==safe.vocab and native.get_bos_token_id()==s['<|bos|>'],'Native wrapper identity mismatch')
    samples=['','Hello, world!','The answer is A.',' A',' B',' C',' D','1234567890','人工智能与机器学习。','こんにちは世界','def forward(self, x):\n    return x','  spaces\n\n\tindent','Unicode: café, naïve, 🚀',*s]
    rng=random.Random(SEED)
    alphabet='abc ABC123\n\t中文日语é🚀，。'
    samples += [''.join(rng.choices(alphabet,k=rng.randrange(1,128))) for _ in range(128)]
    old=read(BASE/'own_base_standard.json')['results']['samples']
    for rows in old.values():
        for row in rows:samples += [row['arguments'][0][0],*[a[1] for a in row['arguments']]]
    for text in samples:
        a=native.encode(text);b=safe.encode(text);need(a==b and safe.decode(b)==native.decode(a)==text,'Wrapper ordinary encode/decode mismatch')
        need(native.encode(text,prepend='<|bos|>')==[s['<|bos|>'],*b],'Native BOS mismatch')
    need(native.encode(samples[:32])==[safe.encode(t) for t in samples[:32]],'Native batch mismatch')
    tb=torch.load(REMOTE/'tokenizer/token_bytes.pt',map_location='cpu',weights_only=True)
    need(isinstance(tb,torch.Tensor) and tb.shape==(65536,) and tb.dtype==torch.int32,'Invalid published token_bytes tensor')
    # Publisher's original algorithm decodes each token separately (replacement bytes for invalid UTF-8).
    published_expected=torch.tensor([0 if i in set(s.values()) else len(native.decode([i]).encode('utf-8')) for i in range(65536)],dtype=torch.int32)
    need(torch.equal(tb,published_expected),'Published token_bytes differs from native algorithm')
    write(d/'conversion_receipt.json',dict(status='TOKENIZER_SAFE_CONVERSION_AND_WRAPPER_EQUIVALENCE_PASS',source_pickle_sha256=ASSETS[PKL][1],tokenizer_sha256=sha(d/'tokenizer.json'),tokenizer_format='tiktoken_json',vocab_size=65536,full_token_checks=65536,ordinary_text_checks=len(samples),publisher_token_bytes_checks=65536,special_tokens=s,pickle_deserialized=False,rustbpe_mode=guard,scope='Native wrapper reconstructed from exact static data, not direct pickle deserialization; verified against frozen Adapter.'))

def run_module(name,args):
    # Execute the actual frozen workflow in this process so the training-only import guard, if needed, is scoped.
    import runpy
    previous=sys.argv;sys.argv=[name,*map(str,args)]
    try:runpy.run_module('Workflows.Phase_E_Model_Evaluation.'+name,run_name='__main__')
    finally:sys.argv=previous

def preflight(d):
    from Evaluation.protocol import verify
    import torch
    p,tasks=verify(BASE/'protocol.json');need(len(tasks)==6,'Task count mismatch')
    need(torch.cuda.is_available() and torch.cuda.device_count()==1,'Expected one visible CUDA GPU')
    subprocess.run(['git','-C',str(NATIVE),'fsck','--full'],check=True)
    subprocess.run(['git','-C',str(NATIVE),'apply','--check',str(REMOTE/'course_patch.diff')],check=True)
    # The two audited patch hunks affect training target buffers only; not applied.
    write(d/'preflight.json',dict(status='PREFLIGHT_PASS',protocol_sha256=OLD['protocol.json'],protocol_context=p['context'],tasks={k:len(v['records']) for k,v in p['tasks'].items()},gpu=torch.cuda.get_device_name(0),source_commit=COMMIT,source_tree=TREE,patch_applied=False,backup_verified=False,formal_sft_authorized=False))

def registry(d):
    setup_native()
    a=read(BASE/'assets.json');need(a['models']['own_base']==read(BASE/'registry.json')['models']['own_base'],'Original own registry changed')
    def asset(path):return {'path':str(path),'sha256':sha(path)}
    a['provenance']='EXP002 pre-report operator-requested evaluation; original own assets and pinned reference repository verified; derived tokenizer exact static conversion; no SFT authorization.'
    a['models']['reference_base']=dict(kind='reference',family='nanochat',stage='base',repo='sh-lee/nanochat-d12-base',revision=REV,source_revision=COMMIT,source_dir=str(NATIVE),layout='nanochat_d6d86cb_native',context=2048,weights=asset(REMOTE/MODEL),config=asset(REMOTE/CONFIG),tokenizer=asset(TOK),tokenizer_format='tiktoken_json',tokenizer_provenance='Literal extraction of pinned tokenizer.pkl '+ASSETS[PKL][1]+'; conversion receipt '+sha(TOK.parent/'conversion_receipt.json'))
    write(d/'assets.json',a)
    run_module('workflow02_reference_models',['--experiment','exp002','--assets',d/'assets.json','--output',d/'registry.json','--smoke-device','cuda:0'])
    r=read(d/'registry.json');need(set(r['loading_smoke'])==set(MID) and all(math.isfinite(x['finite_score']) for x in r['loading_smoke'].values()),'Strict load smoke missing')
    need(r['models']['own_base']==read(BASE/'registry.json')['models']['own_base'],'Own identity changed')

def standard(d):
    setup_native();run_module('workflow03_evaluate_base',['--protocol',BASE/'protocol.json','--registry',REG,'--model-id','reference_base','--device','cuda:0','--output',d/'standard.json'])
def load_model(mid):
    if mid=='reference_base':setup_native()
    from Evaluation.model_registry import load_adapter
    import torch
    a=load_adapter(read(REG),mid,'cuda:0');need(all(torch.isfinite(p).all().item() for p in a.model.parameters()),'Nonfinite model parameter')
    count=sum(p.numel() for p in a.model.parameters());need(count=={'own_base':184830720,'reference_base':185597952}[mid],f'Unexpected model parameter count: {count}');log('MODEL_PARAMETERS',mid,count);return a

def result_for(mid):
    return read(BASE/'own_base_standard.json' if mid=='own_base' else OUT/'04_reference_standard/standard.json')
def argmax(scores): return max(range(len(scores)),key=scores.__getitem__)
def ceval(d,mid):
    adapter=load_model(mid);adapter.context=read(BASE/'protocol.json')['context']
    result=result_for(mid);rows=[]
    prior=[adapter.loglikelihood('答案：',' '+x)[0] for x in LETTERS]
    for task,samples in result['results']['samples'].items():
        if not task.startswith('ceval-'):continue
        for row in samples:
            doc=row['doc'];gold=LETTERS.index(doc['answer']);args=row['arguments'];prompt=args[0][0];labels=[x[1] for x in args]
            need(labels==[' A',' B',' C',' D'] and all(x[0]==prompt for x in args),'Unexpected C-Eval request format')
            choices=[doc[k] for k in LETTERS];suffix='\n'+'\n'.join(f'{k}. {v}' for k,v in zip(LETTERS,choices))+'\n答案：'
            need(prompt.endswith(suffix),'Prompt does not match option text: '+task)
            head=prompt[:-len(suffix)]
            baseline=[float(x[0]) for x in row['filtered_resps']]
            # Re-score exact original requests to detect accidental numerical/protocol differences.
            replay=[adapter.loglikelihood(prompt,x)[0] for x in labels]
            need(all(math.isfinite(v) for v in replay),'Nonfinite replay')
            # Cyclic rotations place each correct answer in each label exactly once.
            rotations=[]
            for shift in range(4):
                perm=[(j+shift)%4 for j in range(4)]
                q=head+'\n'+'\n'.join(f'{k}. {choices[i]}' for k,i in zip(LETTERS,perm))+'\n答案：'
                scores=[adapter.loglikelihood(q,x)[0] for x in labels]
                pred=argmax(scores);rotations.append(dict(permutation=perm,gold_label=perm.index(gold),prediction_label=pred,prediction_original=perm[pred],scores=scores))
            # Answer-text scoring is supplemental; keep original question, remove labels/option list.
            text_prompt=head+'\n答案：';text_scores=[];text_norm=[]
            for c in choices:
                pre,tgt=adapter.encode_pair(text_prompt,' '+c);score=adapter.score_tokens(pre,tgt)[0];text_scores.append(score);text_norm.append(score/len(tgt))
            # Explicit content-free prior, same answer labels; not official benchmark.
            calibrated=[x-y for x,y in zip(replay,prior)]
            rows.append(dict(task=task,doc_id=row['doc_id'],doc_sha256=row['doc_hash'],gold=gold,original_scores=baseline,replay_scores=replay,replay_max_abs_delta=max(abs(x-y) for x,y in zip(baseline,replay)),rotations=rotations,text_scores=text_scores,text_token_normalized=text_norm,prior_scores=prior,calibrated_scores=calibrated))
        log('CEVAL_DIAGNOSTIC',mid,task,len(samples))
    need(len(rows)==96,'C-Eval sample count mismatch')
    def summary(preds,golds):return dict(count=len(preds),accuracy=sum(x==y for x,y in zip(preds,golds))/len(preds),label_counts={k:preds.count(i) for i,k in enumerate(LETTERS)})
    g=[x['gold'] for x in rows]; rot=[r for x in rows for r in x['rotations']]
    write(d/'diagnostic.json',dict(status='CEVAL_DIAGNOSTIC_COMPLETE',model_id=mid,protocol_sha256=OLD['protocol.json'],registry_sha256=sha(REG),original=summary([argmax(x['original_scores']) for x in rows],g),replay=summary([argmax(x['replay_scores']) for x in rows],g),rotation=summary([r['prediction_label'] for r in rot],[r['gold_label'] for r in rot]),answer_text=summary([argmax(x['text_scores']) for x in rows],g),answer_text_token_normalized=summary([argmax(x['text_token_normalized']) for x in rows],g),prior_calibrated=summary([argmax(x['calibrated_scores']) for x in rows],g),replay_max_abs_delta=max(x['replay_max_abs_delta'] for x in rows),audit=dict(adapter.audit),rows=rows,note='Supplemental diagnostics only; answer-text and prior scoring are not official C-Eval. Rotation accuracy over 384 requests; counts describe presented positions.'))

def corpus(d):
    # Deterministic uniform reservoir from all nonempty validation docs, fixed prefix independent of tokenizer.
    import yaml
    cfg=yaml.safe_load((EVID/'EXP002_formal_frozen.yaml').read_text())
    # Read exact configured validation path; if schema differs, fail, never select another dataset silently.
    need(Path(cfg['preparation']['source']['val_source']).resolve()==VAL.resolve(),'Validation path differs from frozen config')
    before=sha(VAL);rng=random.Random(SEED);reservoir=[];n=0
    with VAL.open(encoding='utf-8') as f:
        for lineno,line in enumerate(f,1):
            if not line.strip():continue
            obj=json.loads(line);text=obj['text'];need(isinstance(text,str),'Invalid raw text')
            if not text.strip():continue
            n+=1;prefix=text[:CHAR_CAP];item=dict(line=lineno,doc_sha256=hashlib.sha256(text.encode('utf-8')).hexdigest(),text=prefix,utf8_bytes=len(prefix.encode('utf-8')))
            if len(reservoir)<DOC_CAP:reservoir.append(item)
            else:
                k=rng.randrange(n)
                if k<DOC_CAP:reservoir[k]=item
    need(len(reservoir)==DOC_CAP and sha(VAL)==before,'Insufficient documents or validation file changed')
    reservoir.sort(key=lambda x:x['line']);write(d/'corpus.json',dict(status='BPB_CORPUS_FROZEN',source=str(VAL),source_sha256=before,source_hash_basis='observed full file hash; not independently pinned by earlier evidence',seed=SEED,eligible_docs=n,documents=reservoir,char_cap=CHAR_CAP,bytes=sum(x['utf8_bytes'] for x in reservoir),policy='Uniform deterministic reservoir; first 1024 Unicode code points; same exact UTF-8 bytes; no EOS; BOS context; common 2048-token max context.'))

def bpb(d,mid):
    adapter=load_model(mid);cpath=OUT/'07_bpb_corpus/corpus.json';c=read(cpath);need(adapter.context>=2048,'Model context below BPB policy');adapter.context=2048
    rows=[]
    for row in c['documents']:
        text=row['text'];ids=adapter.encode(text);need(ids and adapter.decode(ids)==text,'BPB text roundtrip mismatch')
        need(len(ids)<=2048,'BPB text exceeds shared context; no truncation permitted')
        # Chunk logit allocation without truncating target or dropping available prefix context.
        nll=0.
        for i in range(0,len(ids),128):
            score,_=adapter.score_tokens([adapter.bos,*ids[:i]],ids[i:i+128]);nll-=score
        rows.append(dict(line=row['line'],text_sha256=hashlib.sha256(text.encode('utf-8')).hexdigest(),utf8_bytes=row['utf8_bytes'],tokens=len(ids),nll_nats=nll))
        if len(rows)%32==0:log('BPB',mid,len(rows),'/',len(c['documents']))
    nll=math.fsum(x['nll_nats'] for x in rows);tokens=sum(x['tokens'] for x in rows);nbytes=sum(x['utf8_bytes'] for x in rows)
    need(nbytes==c['bytes'] and math.isfinite(nll) and nll>0,'Invalid BPB aggregate')
    write(d/'bpb.json',dict(status='BPB_COMPLETE',model_id=mid,model_parameters=sum(p.numel() for p in adapter.model.parameters()),registry_sha256=sha(REG),corpus_sha256=sha(cpath),documents=len(rows),utf8_bytes=nbytes,tokens=tokens,total_nll_nats=nll,bpb=nll/(math.log(2)*nbytes),token_ppl=math.exp(nll/tokens),rows=rows,audit=dict(adapter.audit),note='Same raw UTF-8 text bytes, model-specific ordinary tokenization; no publisher token_bytes denominator, no EOS. PPL is model-specific, not cross-tokenizer comparable.'))

def inference(d,mid):
    if mid=='reference_base':setup_native()
    run_module('workflow05_benchmark_inference',['--protocol',BASE/'protocol.json','--registry',REG,'--model-id',mid,'--device','cuda:0','--output',d/'inference.json','--warmup',5,'--repeat',20,'--idle-confirmed'])
    # E05 TTFT includes first sampled token; add isolated prefill-forward latency/throughput, separate from TTFT.
    import torch
    from Evaluation.benchmark import prepare_cases,sync
    adapter=load_model(mid);cases=prepare_cases(adapter);seen=set();rows=[]
    with torch.inference_mode():
        for kind,label,ids,budget in cases:
            if (kind,label) in seen:continue
            seen.add((kind,label));x=torch.tensor([ids],device=adapter.device,dtype=torch.long);times=[]
            for rep in range(25):
                sync(adapter.device);start=time.perf_counter();logits=adapter.logits(x);sync(adapter.device);elapsed=time.perf_counter()-start;del logits
                if rep>=5:times.append(elapsed)
            rows.append(dict(kind=kind,label=label,prompt_tokens=len(ids),seconds=times,p50_seconds=statistics.median(times),p95_seconds=sorted(times)[18],tokens_per_second_p50=len(ids)/statistics.median(times)))
    write(d/'prefill_forward.json',dict(status='PREFILL_FORWARD_COMPLETE',model_id=mid,registry_sha256=sha(REG),warmup=5,repeat=20,rows=rows,note='Full prompt logits without KV-cache construction; supplemental forward prefill latency, not cached generation TTFT. E05 is authoritative for cached first-token and decode timings.'))

def recompute(mid):
    from Evaluation.protocol import digest
    report=result_for(mid);p=read(BASE/'protocol.json');need(report['protocol_sha256']==OLD['protocol.json'],'Result protocol mismatch')
    expected_reg=OLD['registry.json'] if mid=='own_base' else sha(REG)
    need(report['registry_sha256']==expected_reg and report['model_identity']==read(REG)['models'][mid],'Model binding mismatch')
    out={}
    for task,record in p['tasks'].items():
        rows=report['results']['samples'][task];need([digest(x['doc']) for x in rows]==[x['doc_sha256'] for x in record['records']],'Doc identity mismatch: '+task)
        n=correct=norm=0
        for row in rows:
            scores=[x[0] for x in row['filtered_resps']];need(len(scores)==4 and all(math.isfinite(x) for x in scores),'Invalid option scores')
            # lm-eval MCQ length normalization uses character length of choices, not model token counts.
            args=row['arguments'];delimiter=record['task_config']['target_delimiter']; choices=row['doc']['choices']['text'] if task=='arc_easy' else list(LETTERS);need([a[1] for a in args]==[delimiter+c for c in choices],'Unexpected choice serialization');lens=[len(c) for c in choices];need(all(l>0 for l in lens),'Empty choice')
            pred=argmax(scores);pred_norm=argmax([s/l for s,l in zip(scores,lens)])
            gold=int(row['target']);need(int(row['acc'])==int(pred==gold),'Raw acc mismatch');correct+=int(pred==gold);norm+=int(pred_norm==gold);n+=1
            need(int(row['acc_norm'])==int(pred_norm==gold),'Raw acc_norm mismatch')
        reported=report['results']['results'][task];need(math.isclose(correct/n,reported['acc,none'],abs_tol=1e-12) and math.isclose(norm/n,reported['acc_norm,none'],abs_tol=1e-12),'Aggregate accuracy mismatch')
        out[task]=dict(n=n,correct=correct,acc=correct/n,acc_norm=norm/n)
    return out

def audit(d):
    own=recompute('own_base');ref=recompute('reference_base');a=read(OUT/'08_bpb_own/bpb.json');b=read(OUT/'09_bpb_reference/bpb.json')
    need(a['corpus_sha256']==b['corpus_sha256']==sha(OUT/'07_bpb_corpus/corpus.json'),'BPB corpus mismatch')
    need([(x['line'],x['text_sha256'],x['utf8_bytes']) for x in a['rows']]==[(x['line'],x['text_sha256'],x['utf8_bytes']) for x in b['rows']],'BPB raw samples mismatch')
    for z in (a,b):need(math.isclose(z['bpb'],math.fsum(x['nll_nats'] for x in z['rows'])/(math.log(2)*sum(x['utf8_bytes'] for x in z['rows'])),rel_tol=1e-12),'BPB recomputation mismatch')
    perf=[read(OUT/f'{stage}/inference.json') for stage in ('10_inference_own','11_inference_reference')]
    for mid,r in zip(MID,perf):
        need(r['status']=='ENGINE_BENCHMARK_COMPLETE' and r['model_id']==mid and r['warmup']==5 and r['repeat']==20 and r['protocol_sha256']==OLD['protocol.json'] and r['registry_sha256']==sha(REG),'Inference identity mismatch')
        need(len(r['rows'])==12 and all(len(x['trials'])==20 and all(t['completion_tokens']==x['output_budget'] for t in x['trials']) for x in r['rows']),'Incomplete inference trials')
    need(perf[0]['environment']==perf[1]['environment'],'Inference environments differ')
    diag={m:read(OUT/f'{s}/diagnostic.json') for m,s in zip(MID,('05_ceval_own','06_ceval_reference'))}
    write(d/'pre_report_evidence_summary.json',dict(status='PRE_REPORT_EVALUATION_EVIDENCE_COMPLETE',formal_sft_authorized=False,backup_verified=False,standard={'own_base':own,'reference_base':ref},ceval={m:{k:r[k] for k in ('original','replay','rotation','answer_text','answer_text_token_normalized','prior_calibrated','replay_max_abs_delta')} for m,r in diag.items()},bpb={m:{k:r[k] for k in ('bpb','utf8_bytes','tokens','documents','token_ppl')} for m,r in zip(MID,(a,b))},inference_files=['10_inference_own/inference.json','11_inference_reference/inference.json'],note='Evidence ready for independent review and report; no final scientific report generated, no SFT authorization, no independent backup claimed. Supplemental diagnostics and BPB sampling policy are new, separate from frozen E03.'))

WORKERS={'01_preflight':preflight,'02_tokenizer':stage_tokenizer,'03_registry':registry,'04_reference_standard':standard,'05_ceval_own':lambda d:ceval(d,'own_base'),'06_ceval_reference':lambda d:ceval(d,'reference_base'),'07_bpb_corpus':corpus,'08_bpb_own':lambda d:bpb(d,'own_base'),'09_bpb_reference':lambda d:bpb(d,'reference_base'),'10_inference_own':lambda d:inference(d,'own_base'),'11_inference_reference':lambda d:inference(d,'reference_base'),'12_audit':audit}

def stage_hashes(d):return {str(p.relative_to(d)):sha(p) for p in sorted(d.rglob('*')) if p.is_file() and p.name!='stage_receipt.json'}
def run_stage(name):
    d=OUT/name;receipt=d/'stage_receipt.json'
    if receipt.exists():
        r=read(receipt);need(r['status']=='PASS' and r['stage']==name and r['files']==stage_hashes(d),'Completed stage integrity mismatch: '+name);log('RESUME_VERIFIED_SKIP',name);return
    if d.exists():
        attempts=OUT/'failed_attempts';attempts.mkdir(exist_ok=True);d.rename(attempts/(name+'_'+utc()))
    d.mkdir();gpu_idle();log('START',name)
    cmd=[str(PY),'-I','-B','-u',str(Path(__file__).resolve()),'--worker',name]
    t=time.monotonic()
    with (d/'stage.log').open('w',encoding='utf-8') as f:
        with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as child:
            try:
                for line in child.stdout:print(line,end='',flush=True);f.write(line);f.flush()
                rc=child.wait()
            except BaseException:
                child.terminate();child.wait();raise
    need(rc==0,f'{name} failed ({rc}); see {d}/stage.log; rerun same command to resume')
    write(receipt,dict(status='PASS',stage=name,elapsed_seconds=time.monotonic()-t,files=stage_hashes(d),finished_utc=utc()));log('PASS',name)

def package():
    # Only small review evidence; no checkpoints or raw full validation corpus, no failed attempts.
    evidence=OUT/'evidence';evidence.mkdir(exist_ok=True)
    for n in ('pretrain_acceptance.json','protocol.json','registry.json','own_base_standard.json','assets.json'):
        dest=evidence/('original_'+n)
        if dest.exists():checked(dest,OLD[n])
        else:shutil.copyfile(BASE/n,dest)
    shutil.copyfile(Path(__file__).resolve(),evidence/'evaluation_script.py')
    paths=[OUT/'run_binding.json',*sorted(evidence.iterdir())]
    for name in STAGES:paths.extend(sorted(p for p in (OUT/name).rglob('*') if p.is_file()))
    sums=OUT/'SHA256SUMS';sums.write_text(''.join(f'{sha(p)}  {p.relative_to(OUT)}\n' for p in paths),encoding='utf-8')
    archive=OUT.parent/(OUT.name+'.tar.gz');tmp=archive.with_name(archive.name+'.tmp')
    with tarfile.open(tmp,'w:gz') as t:
        for p in [*paths,sums]:t.add(p,arcname=str(p.relative_to(OUT)),recursive=False)
    with tarfile.open(tmp,'r:gz') as t:
        need(len(t.getmembers())==len(paths)+1,'Archive member count mismatch')
        for p in [*paths,sums]:
            with t.extractfile(str(p.relative_to(OUT))) as f:need(hashlib.file_digest(f,'sha256').hexdigest()==sha(p),'Archive readback mismatch')
    tmp.replace(archive);side=Path(str(archive)+'.sha256');side.write_text(f'{sha(archive)}  {archive.name}\n')
    log('EXP002_PRE_REPORT_ALL_IN_ONE_PASS');log('EVIDENCE_ARCHIVE='+str(archive));log('EVIDENCE_SHA256='+sha(archive));log('FORMAL_SFT_AUTHORIZED=false');log('INDEPENDENT_BACKUP_VERIFIED=false')

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--idle-confirmed',action='store_true');parser.add_argument('--worker',choices=STAGES,help=argparse.SUPPRESS);a=parser.parse_args()
    os.umask(0o077);need(Path(sys.executable).resolve()==PY.resolve(),'Use frozen Evaluation Python: '+str(PY));environment()
    if a.worker:
        need((OUT/'run_binding.json').is_file() and (OUT/a.worker).is_dir(),'Worker requires bound parent run and stage directory')
        WORKERS[a.worker](OUT/a.worker);return
    need(a.idle_confirmed,'Confirm GPU exclusive use and no concurrent backup/training via --idle-confirmed')
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        binding=original_check();p=OUT/'run_binding.json'
        if p.exists():need(read(p)==binding,'Run binding changed; refuse to mix results. Inspect prior run; use a separately reviewed new version.')
        else:write(p,binding)
        log('INPUT_IDENTITIES_PASS',OUT)
        try:
            for stage in STAGES:run_stage(stage)
            need(original_check()==binding,'Input identity changed during evaluation');package()
        except BaseException:
            log('PRE_REPORT_INCOMPLETE',OUT);raise

if __name__=='__main__':main()
