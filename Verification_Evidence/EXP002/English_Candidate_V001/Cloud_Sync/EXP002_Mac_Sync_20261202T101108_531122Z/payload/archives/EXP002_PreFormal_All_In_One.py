#!/usr/bin/env python3
"""EXP002 pre-formal readiness, no training entry point. Python >=3.11.
prepare: verify immutable evidence/assets, run Base inference-only baseline, backup,
         export review packet. freeze: validate explicit operator review, freeze plan.
verify: recheck frozen plan. No command starts training or deletes historical files.
"""
import argparse, csv, datetime as dt, hashlib, json, math, os, re, shutil
import subprocess, sys, tarfile, tempfile, zipfile, shlex, xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath
from collections import Counter

DATA=Path('/root/rivermind-data'); SHARED=Path('/root/rivermind-fs')
ROOT=DATA/'post_training/EXP002_english_nanochat_candidate_v001'
ACCEPT=ROOT/'source_reacceptance_runs/20261202T030844_912453Z'
SOURCE=ACCEPT/'source'; READY=ROOT/'runs/20261202T013714_151287Z'
SHAPE=ROOT/'formal_batch_shape_runs/20261202T033014Z_leb2t_ny'
TRAIN=DATA/'venvs/llm_from_scratch_to_chat/bin/python'
EVAL=DATA/'cloud_acceptance/Stage07_e134f42c611e69eb/run_20261201T011327_161317Z/venvs/eval/bin/python'
BASE=DATA/'experiments/exp002_nanochat_185m/EXP002_formal_001/checkpoints/checkpoint_step_7080.pt'
TOK=BASE.parents[1]/'tokenizer.json'; OLD=DATA/'experiments/exp002_nanochat_185m/EXP002_SFT_formal_001/checkpoints/checkpoint_step_18259.pt'
SNAP=ROOT/'published_sources/LLM_From_Scratch_to_Chat_20261202_110353.zip'
SHAPESCRIPT=ROOT/'published_sources/EXP002_Formal_Batch_Shape_Acceptance.py'
HIST=DATA/'experiments/exp002_evaluation/EXP002_post_sft_all_in_one_v1_20261202T004734_687612Z.tar.gz'
COMMIT='53421f6b112d3216d3ff777d93473e295fdeeef0'
MID=READY/'mid_packed_candidate'; SFT=READY/'sft_assistant_candidate'
MID_SHA='1d07085f12dbe8f6d2dd1ceb079d408c17f527894e6c8899570158ad0ca2da6b'
SFT_SHA='4198c3c09269641e94107c40f741a904037fd3e2262cb4a23cc53499c9a9ecb2'
PINS={BASE:'38ff6101448e614ddf91a85aa04469c7b0eb5534b85c59315301471d9304cf2b',TOK:'5090cdd4326839d478ad854c0d0eab802cc05a13d7ba03ac3bda1717f2edeb2f',OLD:'57d6f2bfe20ea5d4d585a14ef9ec930e566e8cb4091f467d0c5d3d649cab0ac4',SNAP:'c423597f250cda6edd5c8315f0284538609c680e52a45e4a4e5f87eed7735cc8',ACCEPT.with_suffix('.tar.gz'):'7a57d85fa916dfeae5d162272620905c0381765abacaac57ba88910d419918b4',SHAPE.with_suffix('.tar.gz'):'72228a300663abf7bf8cb9c23567fcf21d16142e5be3a588ee27bc3386855b9a',READY.with_suffix('.tar.gz'):'559b73c8e8598891241f33d8fb4b7524a8816e0884a43dc9246d5ab1f84e5234',SHAPESCRIPT:'fcd9a73f0aa44a0967f882446fc3d76a28fe603e951099c0becb93cb44c140ad',HIST:'b8f7ab278377195559f85ab55f6e21744526e8aeb9b8fae519fe93dbefe43fc5',MID/'manifest.json':MID_SHA,SFT/'manifest.json':SFT_SHA}
COUNTS={'mid_training':(175312,1854,358517410,3790050),'sft':(20452,202,6791645,69750)}
STAGES={'mid_training':(MID,MID_SHA,4,32,685,34,3e-5,524288),'sft':(SFT,SFT_SHA,4,4,640,32,1e-5,65536)}
FORMAL_ROOT=ROOT/'formal_english_runs'
LIMITS={'fineweb_bpb_relative_increase_max':0.15,'arc_easy_validation_accuracy_drop_max_pp':5,'english_strict_instruction_rate_min':0.2,'english_response_language_rate_min':0.95}

def need(ok,msg):
    if not ok: raise RuntimeError(msg)
def log(*a): print(*a,flush=True)
def now(): return dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,obj):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def pin(p,h):
    p=Path(p);need(p.is_file() and not p.is_symlink() and sha(p)==h,'identity mismatch: '+str(p))
def safe(n):
    p=PurePosixPath(n);return bool(n) and not p.is_absolute() and '..' not in p.parts and '\\' not in n and p.as_posix()==n

def manifest_bytes(b):
    out={}
    for line in b.decode().splitlines():
        h,n=line.split('  ',1);need(re.fullmatch('[0-9a-f]{64}',h) and safe(n) and n not in out,'invalid manifest entry '+n);out[n]=h
    return out

def archive(path,h,manifest_required=True):
    pin(path,h); out={}
    with tarfile.open(path,'r:gz') as t:
        for m in t:
            n=m.name.removeprefix('./')
            if m.isdir():continue
            need(m.isfile() and safe(n) and n not in out and m.size<128*1024**2,'unsafe/oversized evidence member: '+n)
            out[n]=t.extractfile(m).read()
    if manifest_required:
        need('SHA256SUMS' in out,'missing SHA256SUMS'); entries=manifest_bytes(out['SHA256SUMS'])
        need(set(entries)==set(out)-{'SHA256SUMS'},'archive coverage mismatch')
        for n,h in entries.items():need(digest(out[n])==h,'archive member mismatch: '+n)
    return out

def j(b,n):return json.loads(b[n])
def env():
    e=os.environ.copy()
    for k in ('PET_LOCAL_ADDR','GLOO_SOCKET_IFNAME','RANK','LOCAL_RANK','WORLD_SIZE','MASTER_ADDR','MASTER_PORT','PYTHONPATH','PYTHONHOME','CUDA_VISIBLE_DEVICES'):e.pop(k,None)
    e.update(HF_ENDPOINT='https://hf-mirror.com',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_XET='1',HF_HUB_DISABLE_TELEMETRY='1',PYTHONNOUSERSITE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='0,1')
    return e

def gpu_idle():
    p=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip();need(not p,'GPU processes present: '+p)
    r=list(csv.reader(subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.total,memory.used','--format=csv,noheader,nounits'],text=True).splitlines(),skipinitialspace=True))
    need(len(r)==2 and all('RTX 4090' in x[1] for x in r),'expected two RTX 4090');return [{'index':int(x[0]),'name':x[1],'total_mib':int(x[2]),'used_mib':int(x[3])} for x in r]

def preflight():
    need(os.path.ismount(DATA) and os.path.ismount(SHARED),'storage mounts missing');need(TRAIN.is_file() and EVAL.is_file(),'runtime missing')
    need(shutil.disk_usage(DATA).free>=50*1024**3,'need >=50 GiB free persistent storage');return gpu_idle()

def bind_source(a):
    b=j(a,'source_binding.json');need(b['published_commit']==COMMIT and b['published_snapshot_sha256']==PINS[SNAP] and len(b['original_files'])==241,'source binding wrong')
    with zipfile.ZipFile(SNAP) as z:
        for rel,h in b['original_files'].items():
            need(safe(rel),'unsafe source path');pin(SOURCE/rel,h);need(digest(z.read('LLM_From_Scratch_to_Chat/'+rel))==h,'ZIP source mismatch '+rel)
    return b

def audit_shape(a,s):
    r=j(s,'receipt.json');p=j(s,'preflight.json')
    need(r['status']=='FORMAL_BATCH_SHAPE_TECHNICAL_PASS_REVIEW_PENDING' and r['formal_training_authorized'] is False and r['formal_training_started'] is False,'shape status mismatch')
    need(p['source_commit']==r['source_commit']==COMMIT and p['source_archive_sha256']==PINS[SNAP] and p['prior_acceptance_sha256']==PINS[ACCEPT.with_suffix('.tar.gz')] and p['script_sha256']==PINS[SHAPESCRIPT] and digest(s['implementation.py'])==PINS[SHAPESCRIPT],'shape provenance mismatch')
    need(r['strict_resume_rtol']==1e-4 and r['strict_resume_atol']==1e-5 and r['pilot_schedule_changed'] is True,'shape comparison mismatch')
    gpu=min(x['total_mib'] for x in p['gpu']);need(len(p['gpu'])==2 and gpu>0,'invalid GPU record')
    summaries={}; parent_sha=PINS[BASE]
    for stage,(ds,h,micro,accum,steps,warmup,lr,positions) in STAGES.items():
        candidate=j(a,f'configs/{stage}_formal_candidate.json');need(candidate==j(s,f'{stage}_formal_candidate.json'),'candidate changed '+stage)
        need(tuple(candidate[k] for k in ('micro_batch_size','gradient_accumulation_steps','max_steps','warmup_steps','learning_rate'))==(micro,accum,steps,warmup,lr),'candidate shape mismatch')
        st=j(s,f'{stage}_summary.json');need(st==r['stages'][stage] and st['scope']=='pilot' and st['steps']==4 and st['strict_resume']=='PASS' and st['optimizer_updates_including_resume']==8 and st['dataset_sha256']==h and st['parent_sha256']==parent_sha,'stage receipt mismatch')
        need('CHECKPOINT_AND_METRICS_PASS' in s[f'{stage}_compare.log'].decode(),'comparison missing')
        modes={}
        for mode in ('continuous','resumed'):
            pc=j(s,f'{stage}_{mode}.json');expected=dict(candidate,max_steps=4,warmup_steps=1,eval_interval=2,checkpoint_interval=2,keep_last_n_checkpoints=2,log_interval=1,checkpoint_dir=str(SHAPE/stage/mode/'checkpoints'));need(pc==expected,'pilot config mismatch')
            cp=st['checkpoints'][mode];path=SHAPE/stage/mode/'checkpoints/checkpoint_step_4.pt';need(cp['path']==str(path) and cp['bytes']==path.stat().st_size,'pilot checkpoint path/size mismatch');pin(path,cp['sha256'])
            rows=list(csv.DictReader(s[f'{stage}_{mode}_metrics.csv'].decode().splitlines()));tr=[x for x in rows if x['event']=='train'];ev=[x for x in rows if x['event']=='eval'];need([int(x['step']) for x in tr]==[1,2,3,4] and [int(x['step']) for x in ev]==[2,4],'missing metrics')
            for x in tr:
                need(int(x['tokens_seen'])==int(x['step'])*positions and 0<int(x['supervised_tokens'])<=positions,'token count mismatch')
                for k in ('train_loss','grad_norm','adamw_lr','step_time_s','tokens_per_s','supervised_tokens_per_s'):
                    v=float(x[k]);need(math.isfinite(v) and v>=0 and (k not in ('step_time_s','tokens_per_s','supervised_tokens_per_s') or v>0),'invalid '+k)
            for x in ev:need(all(math.isfinite(float(x[k])) and float(x[k])>0 for k in ('val_loss','perplexity')),'invalid eval metrics')
            mem=[x for x in rows if x.get('peak_reserved_bytes')];need(mem and all(int(x['peak_reserved_bytes'])>=int(x['peak_allocated_bytes'])>0 for x in mem),'memory metric invalid')
            reserved=max(int(x['peak_reserved_bytes']) for x in mem);allocated=max(int(x['peak_allocated_bytes']) for x in mem);fraction=reserved/(gpu*1024**2)
            need(fraction<=0.90,'reserved memory exceeds 90% review threshold; stop for capacity review')
            old=st['metrics'][mode];need(old['train']==tr and old['eval']==ev and old['peak_reserved_bytes']==reserved and old['peak_allocated_bytes']==allocated,'receipt metrics mismatch')
            duration=sum(float(x['step_time_s']) for x in tr);supervised=sum(int(x['supervised_tokens']) for x in tr)
            modes[mode]={'peak_allocated_bytes':allocated,'peak_reserved_bytes':reserved,'reserved_fraction':fraction,'nominal_positions_per_s':4*positions/duration,'supervised_tokens_per_s':supervised/duration,'mean_step_time_s':duration/4,'estimated_train_compute_seconds':duration/4*steps,'final_val_loss':float(ev[-1]['val_loss']),'final_val_ppl':float(ev[-1]['perplexity']),'supervised_fraction':supervised/(4*positions),'checkpoint_bytes':cp['bytes']}
        parent_sha=st['checkpoints']['continuous']['sha256'];summaries[stage]=modes
    need(r['memory_review_required'] is False,'memory review flag present');return summaries

def source_runtime():
    sys.path.insert(0,str(SOURCE))

def verify_data(a):
    source_runtime()
    from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
    from Step06_post_training.post03_sft_data import verify_post_training_data
    from Step06_post_training.post04_sft_dataset import SFTDataset
    from Step06_post_training.post06_sft_train import load_training_config
    from Step04_training_pipeline.pipeline05_checkpoint import read_parent_checkpoint
    tok=ByteLevelBPETokenizer.load(TOK);need(tok.fingerprint==PINS[TOK],'tokenizer mismatch')
    for stage,(ds,h,*_) in STAGES.items():
        need(verify_post_training_data(ds,tok,2048,stage=stage,expected_sha256=h)==h,'dataset verification failed')
        m=read(ds/'manifest.json');counts=COUNTS[stage];pad=tok.encode_special('<|bos|>')
        for split,n,tokens in [('train',counts[0],counts[2]),('val',counts[1],counts[3])]:
            d=SFTDataset(ds/split,2048,pad,vocab_size=65536);need(len(d)==n and m['splits'][split]['supervised_tokens']==tokens,'dataset count mismatch')
        log('DATA_OBJECTIVE_READBACK_PASS',stage)
    ck,h=read_parent_checkpoint(BASE,PINS[TOK],target_stage='mid_training',parent_stage='base',scope='formal',expected_parent_sha256=PINS[BASE],expected_parent_steps=7080)
    need(ck['global_step']==7080 and h==PINS[BASE] and ck['model_config']['context_length']==2048,'formal parent wrong');del ck
    log('FORMAL_BASE_PARENT_PASS')

def frozen_assets(a):
    assets=dict(PINS); mirror=j(a,'mirror_manifest.json');protocol=j(a,'evaluation_protocol.json')
    for source,info in mirror.items():
        for entry in info['files'].values():
            p=Path(entry['path']);need(p.resolve().is_relative_to((ROOT/'mirror_cache').resolve()) and p.stat().st_size==entry['bytes'],'cache path/size mismatch');pin(p,entry['sha256']);assets[p]=entry['sha256']
    evalfiles={}
    for n,h in protocol['files'].items():
        need(safe(n) and '/' not in n,'unexpected frozen eval name')
        matches=[p for p in READY.rglob(n) if p.is_file() and not p.is_symlink() and sha(p)==h]
        need(matches,'frozen eval file missing: '+n);p=sorted(matches)[0];pin(p,h);evalfiles[n]=str(p);assets[p]=h
    for ds,_,*rest in STAGES.values():
        m=read(ds/'manifest.json')
        marker=ds/'_SUCCESS';need(marker.is_file() and not marker.is_symlink(),'dataset completion marker missing');assets[marker]=sha(marker)
        for n,h in m['files'].items():
            need(safe(n),'dataset filename unsafe');pin(ds/n,h);assets[ds/n]=h
    return assets,evalfiles

def run_cmd(argv,logpath):
    log('COMMAND',*map(str,argv));
    with Path(logpath).open('x',encoding='utf-8') as f:
        with subprocess.Popen(list(map(str,argv)),cwd=SOURCE,env=env(),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as p:
            for line in p.stdout:f.write(line);f.flush();print(line,end='',flush=True)
            need(p.wait()==0,'command failed: '+str(logpath))

def walk_numbers(x,path=''):
    if isinstance(x,dict):
        for k,v in x.items():yield from walk_numbers(v,path+'/'+str(k).replace('~','~0').replace('/','~1'))
    elif isinstance(x,list):
        for i,v in enumerate(x):yield from walk_numbers(v,path+'/'+str(i))
    elif type(x) in (float,int):yield path,x

def historical_bpb(out):
    # The historical archive is pinned; do not substitute rounded terminal numbers.
    # Copy the relevant actual reports for operator selection of the aggregate Base result.
    hist=archive(HIST,PINS[HIST],manifest_required=False);hits=[]; inventory=[]
    for n,b in sorted(hist.items()):
        if not ('bpb' in n.lower() or 'report' in n.lower()) or not n.endswith('.json'):continue
        try:x=json.loads(b)
        except (ValueError,UnicodeError):continue
        inventory.append({'member':n,'sha256':digest(b)})
        for path,v in walk_numbers(x):
            if math.isfinite(v) and v>0 and (abs(v-0.982030)<=0.0000006 or 'bpb' in path.lower() or 'bits_per_byte' in path.lower()) and len(hits)<10000:
                hits.append({'member':n,'json_pointer':path,'value':v,'member_sha256':digest(b)})
        target=out/'historical_bpb'/n;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(b)
    # Never assume a matching number establishes model/protocol identity.
    write(out/'historical_bpb_candidates.json',{'archive_sha256':PINS[HIST],'expected_rounded_from_prior_report':0.982030,'inventory':inventory,'candidates':[dict(id=i+1,**v) for i,v in enumerate(hits)],'operator_must_verify':'Own Base step7080 aggregate, exact original 256 texts, denominator and scoring method; same protocol reused for later comparison.'})
    inventory_paths=[]
    for path in sorted(HIST.parent.rglob('*')):
        if path.is_file() and not path.is_symlink() and ('bpb' in str(path.relative_to(HIST.parent)).lower() or 'fineweb' in str(path.relative_to(HIST.parent)).lower()) and path.stat().st_size<=128*1024**2:
            inventory_paths.append({'path':str(path),'sha256':sha(path),'bytes':path.stat().st_size})
    write(out/'historical_bpb_cloud_file_inventory.json',inventory_paths)
    if not hits:log('BPB_AGGREGATE_CANDIDATE_NOT_FOUND: review packet will retain source reports; freeze requires a valid candidate')

def baseline_worker(out):
    source_runtime()
    import torch, pyarrow.parquet as pq, importlib.metadata as md
    from Step05_inference_pipeline.inference00_config import InferenceConfig
    from Step05_inference_pipeline.inference01_loader import load_for_inference
    from Step04_training_pipeline.pipeline06_evaluator import evaluate
    from Step02_data.data06_data_loader import build_dataloader
    from Step06_post_training.post04_sft_dataset import SFTDataset
    from Evaluation.adapters.base import ModelAdapter
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    need(torch.cuda.is_available(),'CUDA required for inference-only baseline');pin(BASE,PINS[BASE]);pin(TOK,PINS[TOK]);pin(SFT/'manifest.json',SFT_SHA)
    model,tok,step=load_for_inference(InferenceConfig(checkpoint_path=str(BASE),tokenizer_path=str(TOK),device='cuda:0'))
    need(step==7080 and tok.fingerprint==PINS[TOK] and next(model.parameters()).dtype==torch.float32,'Base evaluation identity/precision mismatch')
    class BaseAdapter(ModelAdapter):
        def __init__(self):super().__init__();self.model=model;self.context=2048;self.bos=tok.encode_special('<|bos|>')
        def encode(self,text):return tok.encode_ordinary(text)
        def logits(self,ids):return model(ids)
    adapter=BaseAdapter();d=SFTDataset(SFT/'val',2048,tok.encode_special('<|bos|>'),vocab_size=65536);need(len(d)==202,'validation sample mismatch')
    metrics=evaluate(model,build_dataloader(d,4),next(model.parameters()).device);need(all(math.isfinite(v) and v>0 for v in metrics.values()),'invalid assistant baseline')
    result={'base_sha256':PINS[BASE],'tokenizer_sha256':PINS[TOK],'step':step,'precision':'fp32_tf32_off','assistant_validation':{'samples':202,'supervised_tokens':69750,'dataset_sha256':SFT_SHA,'assistant_loss':metrics['val_loss'],'assistant_ppl':metrics['perplexity']},'mcq':{},'versions':{'torch':str(torch.__version__),'pyarrow':md.version('pyarrow')}}
    protocol=read(out/'evaluation_plan.json');mirror=read(out/'mirror_manifest.json')
    for key,source,split,count in [('ARC-Easy','arc','ARC-Easy_validation',570),('ARC-Challenge','arc','ARC-Challenge_validation',299),('MMLU','mmlu','validation',1531)]:
        records=[]
        for rel in mirror[source]['splits'][split]:
            entry=mirror[source]['files'][rel];pin(entry['path'],entry['sha256']);records.extend(pq.read_table(entry['path']).to_pylist())
        need(len(records)==count,'validation row count mismatch '+key);correct=0;before=Counter(adapter.audit)
        with (out/f'base_{key}_validation_predictions.jsonl').open('x',encoding='utf-8') as f:
            for i,r in enumerate(records):
                if source=='arc':
                    opts=r['choices'];labels=list(opts['label']);texts=list(opts['text']);gold=labels.index(r['answerKey'])
                else:texts=list(r['choices']);gold=int(r['answer'])
                need(2<=len(texts)<=26 and 0<=gold<len(texts) and isinstance(r['question'],str) and all(isinstance(x,str) and x for x in texts),'unexpected MCQ schema')
                labels=[chr(65+k) for k in range(len(texts))];prompt='Question: '+r['question']+'\n'+'\n'.join(f'{l}. {t}' for l,t in zip(labels,texts))+'\nAnswer:'
                scores=[adapter.loglikelihood(prompt,' '+l)[0] for l in labels];pred=max(range(len(scores)),key=scores.__getitem__);correct+=pred==gold
                f.write(json.dumps({'index':i,'gold':gold,'predicted':pred,'scores':scores,'prompt_sha256':digest(prompt.encode())},allow_nan=False)+'\n')
                if (i+1)%100==0:log('BASE_VALIDATION_PROGRESS',key,i+1,count)
        audit=dict(Counter(adapter.audit)-before);need(audit.get('left_truncated_requests',0)==0,'MCQ context truncated; protocol review required')
        result['mcq'][key]={'split':split,'count':count,'correct':correct,'accuracy':correct/count,'audit':audit}
        log('BASE_VALIDATION_PASS',key,correct,count)
    result['evaluation_plan_sha256']=sha(out/'evaluation_plan.json');write(out/'base_validation.json',result);log('BASE_VALIDATION_COMPLETE')

def make_manifest(directory,exclude=()):
    return {p.relative_to(directory).as_posix():sha(p) for p in sorted(directory.rglob('*')) if p.is_file() and p.relative_to(directory).as_posix() not in exclude}
def verify_dir(directory,entries):
    for n,h in entries.items():need(safe(n),'bad directory manifest');pin(directory/n,h)
def export_packet(out,name):
    dest=SHARED/name;dest.mkdir();archive_path=dest/(name+'.tar.gz')
    with tarfile.open(archive_path,'x:gz') as t:
        for p in sorted(out.rglob('*')):
            if p.is_file():t.add(p,arcname=p.relative_to(out).as_posix(),recursive=False)
    h=sha(archive_path);(dest/(archive_path.name+'.sha256')).write_text(f'{h}  {archive_path.name}\n');pin(archive_path,h)
    root_copy=SHARED/archive_path.name;root_side=SHARED/(archive_path.name+'.sha256')
    need(not root_copy.exists() and not root_side.exists(),'root export name collision');shutil.copyfile(archive_path,root_copy);pin(root_copy,h);shutil.copyfile(dest/(archive_path.name+'.sha256'),root_side)
    log('RECEIPT_EXPORT='+str(dest));log('EVIDENCE_ARCHIVE='+str(archive_path));log('EVIDENCE_SHA256='+h);log('DOWNLOAD_FROM_JUICEFS_ROOT='+root_copy.name);log('DOWNLOAD_FROM_JUICEFS_ROOT='+root_side.name)

def backup_assets(assets,run,out):
    # Same-platform recovery copy; not an independent off-platform backup.
    dest=SHARED/('EXP002_preformal_backup_'+run.name);need(not dest.exists(),'backup destination exists')
    total=sum(p.stat().st_size for p in assets);need(shutil.disk_usage(SHARED).free>=total+5*1024**3,'JuiceFS lacks backup space');dest.mkdir()
    entries={}
    for p,h in sorted(assets.items(),key=lambda kv:str(kv[0])):
        rel=p.relative_to(DATA).as_posix();need(safe(rel),'unsafe backup path');pin(p,h);target=dest/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target);pin(target,h);entries[rel]=h;log('BACKUP_READBACK_PASS',rel)
    (dest/'SHA256SUMS').write_text(''.join(f'{h}  {n}\n' for n,h in entries.items()));verify_dir(dest,entries)
    write(out/'backup_receipt.json',{'classification':'same_platform_JuiceFS_recovery_copy_NOT_independent_off_platform_backup','directory':str(dest),'count':len(entries),'bytes':total,'manifest_sha256':sha(dest/'SHA256SUMS'),'files':entries});log('SAME_PLATFORM_BACKUP_READBACK_PASS',len(entries))

def prepare():
    gpu=preflight();log('PREFLIGHT_PASS',gpu)
    for p,h in PINS.items():pin(p,h)
    a=archive(ACCEPT.with_suffix('.tar.gz'),PINS[ACCEPT.with_suffix('.tar.gz')]);s=archive(SHAPE.with_suffix('.tar.gz'),PINS[SHAPE.with_suffix('.tar.gz')]);need(len(a)==43,'reacceptance archive count mismatch')
    binding=bind_source(a);r=j(a,'adapter_receipt.json');need(r['status']=='EXP002_GENERIC_POSTTRAINING_SOURCE_REACCEPTANCE_PASS_FORMAL_REVIEW_PENDING' and r['formal_training_authorized'] is False,'prior acceptance status wrong')
    cases=ET.fromstring(a['phase_c.xml']).findall('.//testcase');need(len(cases)==94 and not any(c.find(k) is not None for c in cases for k in ('failure','error','skipped')),'Phase C XML failed')
    summaries=audit_shape(a,s);log('FORMAL_BATCH_SHAPE_EVIDENCE_AUDIT_PASS')
    assets,evalfiles=frozen_assets(a);verify_data(a)
    runroot=ROOT/'preformal_review_runs';runroot.mkdir(exist_ok=True);run=Path(tempfile.mkdtemp(prefix=now()+'_',dir=runroot));out=run/'review_packet';out.mkdir();log('RUN_DIR='+str(run))
    # Review packet has no weights or official test predictions.
    for n in ('source_binding.json','normalization.json','mirror_manifest.json','evaluation_protocol.json','quality_gate_proposal.json','dataset_budget.json','training_budget_candidate.json','review_samples.jsonl'):(out/n).write_bytes(a[n])
    for stage in STAGES:(out/f'{stage}_formal_candidate.json').write_bytes(a[f'configs/{stage}_formal_candidate.json'])
    write(out/'batch_shape_audit.json',{'archive_sha256':PINS[SHAPE.with_suffix('.tar.gz')],'source_commit':COMMIT,'members':len(s),'gpu':gpu,'metrics':summaries,'scope':'pilot','notes':'compute estimates exclude evaluation, startup, checkpoint and backup overhead; 4-step pilot only'})
    cards=out/'dataset_cards';cards.mkdir();mirror=j(a,'mirror_manifest.json')
    for key,info in mirror.items():shutil.copyfile(info['files'][info['readme']]['path'],cards/(key+'.md'))
    samples=[json.loads(l) for l in a['review_samples.jsonl'].splitlines() if l.strip()];need(len(samples)==96,'expected 96 review samples')
    with (out/'review_samples_readable.txt').open('x',encoding='utf-8') as f:
        for i,row in enumerate(samples,1):
            f.write(f'===== SAMPLE {i:03d}/96 | {row["stage"]} | {row["internal_split"]} | {row["source"]} =====\n')
            for msg in row['messages']:f.write(str(msg['role']).upper()+':\n'+msg['content']+'\n\n')
    write(out/'sample_review_inventory.json',{'count':len(samples),'groups':{str(k):v for k,v in Counter((r['stage'],r['internal_split'],r['source']) for r in samples).items()},'limitations':['sample review not entire corpus','heuristic English filter','exact hash exclusion only; semantic contamination unverified']})
    # Bind existing frozen smoke suite, not a replacement invented after training.
    smoke=Path(evalfiles['english_smoke.json']);shutil.copyfile(smoke,out/'english_smoke.json')
    write(out/'evaluation_plan.json',{'version':'EXP002_english_validation_v1','source_commit':COMMIT,'base_sha256':PINS[BASE],'tokenizer_sha256':PINS[TOK],'frozen_eval_files':{n:{'path':p,'sha256':j(a,'evaluation_protocol.json')['files'][n]} for n,p in evalfiles.items()},'assistant_validation':{'dataset_sha256':SFT_SHA,'samples':202,'full_split':True,'precision':'fp32_tf32_off','batch_size':4},'mcq_validation':{'splits':{'ARC-Easy':570,'ARC-Challenge':299,'MMLU':1531},'method':'custom zero-shot answer-letter conditional loglikelihood; Question: {question}\\nA. {choice} ... \\nAnswer: then score space + letter; map original labels to sequential letters; ties first; context=2048; use project ModelAdapter.loglikelihood; no truncation','note':'not lm-eval leaderboard; do not compare to historical 55% subset score'},'fineweb_bpb':'reuse exact prior frozen 256-text protocol and verified aggregate Base result; operator must identify correct artifact before freeze','english_instruction':'frozen english_smoke.json; strict checks/denominator and English compliance rubric must be explicitly documented and approved before freeze; no claim of ChatCORE or IFEval','quality_thresholds':LIMITS,'official_test_model_selection':False,'official_test_execution':'not executed in this tool; final locked evaluation only','generation_budgets':[64,128,256]})
    historical_bpb(out)
    log('BASE_INFERENCE_ONLY_START');run_cmd([EVAL,'-I','-B','-u',Path(__file__).resolve(),'_baseline','--packet',out],out/'baseline_execution.log');need((out/'base_validation.json').is_file(),'baseline output missing')
    backup_assets(assets,run,out)
    # Check both formal configs with the actual shared loader after changing only output path.
    from Step06_post_training.post06_sft_train import load_training_config
    for stage in STAGES:
        path=out/f'{stage}_config.json';cfg=j(a,f'configs/{stage}_formal_candidate.json');cfg['checkpoint_dir']=str(FORMAL_ROOT/run.name/stage/'checkpoints');write(path,cfg);load_training_config(path)
    write(out/'asset_pins.json',{str(p):h for p,h in assets.items()})
    shutil.copyfile(Path(__file__).resolve(),out/'implementation.py')
    # Review is bound to immutable packet; no automatic acceptance of human gates.
    entries=make_manifest(out);write(run/'review_manifest.json',entries);binding_sha=sha(run/'review_manifest.json')
    write(run/'review_template.json',{'run_dir':str(run),'review_manifest_sha256':binding_sha,'reviewer':'','reviewed_utc':'','dataset_licenses':{k:{'license':'','evidence_and_conditions':'','approved_for_intended_use':False} for k in mirror},'language_quality':{'reviewed_samples':0,'acceptable_samples':0,'issues_and_disposition':'','approved':False},'semantic_overlap':{'reviewed_exact_exclusion_and_residual_risk':False,'notes':''},'fineweb_bpb_candidate_id':None,'fineweb_base_identity_and_protocol_verified':False,'fineweb_protocol_details':'','fineweb_text_files':[],'fineweb_scorer_identity':'','english_strict_scoring_rubric':'','english_language_compliance_rubric':'','evaluation_protocol_approved':False,'quality_thresholds':LIMITS,'quality_thresholds_approved':False,'candidate_configs_approved':False,'backup_policy':{'mode':'','reason':'','external_receipt_path':'','external_receipt_sha256':''},'approve_configuration_freeze':False})
    (run/'REVIEW_INSTRUCTIONS.txt').write_text('Review packet contains original dataset cards, 96 samples, normalization limitations, actual Base validation, BPB candidates, config and backup receipt. Edit review_template.json and save as review_approved.json. License approval requires each dataset terms/conditions, not merely README license tag. Reject or stop if any unaddressed material quality issue. Record strict smoke scoring including rule per case, denominator, 64/128/256 generation budget selection, English compliance including numeric/code-only outputs, and semantic review limits. BPB candidate ID must identify own Base aggregate on exact prior fixed texts. Populate fineweb_text_files as a list of {path, sha256} for original fixed text inputs on persistent storage; do not choose a new corpus. Use historical report to locate and verify original files. Record scorer protocol, text/byte count, context and settings in fineweb_protocol_details; provide historical scorer identity in fineweb_scorer_identity. Backup mode: external_verified (provide receipt path + SHA256 on persistent/shared storage and human verification) OR same_platform_only_explicit_waiver (give reason; not independent backup). No formal training is authorized by prepare/freeze.\n',encoding='utf-8')
    # Export only review materials, not large backups, to a unique folder and print direct path.
    export_packet(run,'EXP002_preformal_review_'+run.name)
    log('PREFORMAL_AUTOMATED_CHECKS_PASS_HUMAN_REVIEW_PENDING');log('REVIEW_MANIFEST_SHA256='+binding_sha);log('FORMAL_TRAINING_AUTHORIZED=false')

def validate_review(review,run,out):
    need(review.get('run_dir')==str(run) and review['review_manifest_sha256']==sha(run/'review_manifest.json'),'review bound to wrong packet')
    need(isinstance(review['reviewer'],str) and review['reviewer'].strip() and review['reviewed_utc'].strip(),'reviewer/date missing')
    mirror=read(out/'mirror_manifest.json');need(set(review['dataset_licenses'])==set(mirror),'license sources missing')
    for k,v in review['dataset_licenses'].items():need(v['approved_for_intended_use'] is True and v['license'].strip() and v['evidence_and_conditions'].strip(),'license not approved: '+k)
    q=review['language_quality'];need(q['reviewed_samples']==96 and type(q['acceptable_samples']) is int and 0<=q['acceptable_samples']<=96 and q['approved'] is True and q['issues_and_disposition'].strip(),'language review missing')
    need(review['semantic_overlap']['reviewed_exact_exclusion_and_residual_risk'] is True and review['semantic_overlap']['notes'].strip(),'semantic risk review missing')
    candidates=read(out/'historical_bpb_candidates.json')['candidates'];chosen=[x for x in candidates if x['id']==review['fineweb_bpb_candidate_id']];need(len(chosen)==1 and review['fineweb_base_identity_and_protocol_verified'] is True and review['fineweb_protocol_details'].strip(),'FineWeb baseline protocol not approved')
    need(abs(chosen[0]['value']-0.982030)<=0.0000006,'selected BPB does not match historical Base aggregate at reported precision')
    need(review['fineweb_scorer_identity'].strip(),'historical FineWeb scorer identity required')
    need(isinstance(review['fineweb_text_files'],list) and bool(review['fineweb_text_files']),'frozen FineWeb text files required')
    for v in review['fineweb_text_files']:
        p=Path(v['path']);need(p.is_absolute() and p.resolve().is_relative_to(DATA.resolve()),'FineWeb text file must be on persistent storage');pin(p,v['sha256'])
    need(review['english_strict_scoring_rubric'].strip() and review['english_language_compliance_rubric'].strip(),'English scoring rubric missing')
    need(review['quality_thresholds']==LIMITS and all(review[k] is True for k in ('evaluation_protocol_approved','quality_thresholds_approved','candidate_configs_approved','approve_configuration_freeze')),'quality or freeze approval missing')
    bp=review['backup_policy'];need(bp['reason'].strip(),'backup reason missing')
    if bp['mode']=='external_verified':
        path=Path(bp['external_receipt_path']);need(path.is_absolute() and (path.resolve().is_relative_to(DATA.resolve()) or path.resolve().is_relative_to(SHARED.resolve())),'external receipt path invalid');pin(path,bp['external_receipt_sha256'])
    else:need(bp['mode']=='same_platform_only_explicit_waiver','explicit backup policy required')
    return chosen[0]

def get_run(path):
    p=Path(path).resolve();need(p.is_relative_to((ROOT/'preformal_review_runs').resolve()) and p.parent==(ROOT/'preformal_review_runs').resolve() and p.is_dir(),'invalid preformal run directory');return p

def recheck_packet(run):
    out=run/'review_packet';entries=read(run/'review_manifest.json');need(set(make_manifest(out))==set(entries),'packet coverage changed');verify_dir(out,entries)
    pins=read(out/'asset_pins.json');need(all(pins.get(str(p))==h for p,h in PINS.items()),'fixed pin set mismatch')
    for p,h in pins.items():pin(p,h)
    a=archive(ACCEPT.with_suffix('.tar.gz'),PINS[ACCEPT.with_suffix('.tar.gz')]);bind_source(a)
    backup=read(out/'backup_receipt.json');dest=Path(backup['directory']);need(dest.parent==SHARED and dest.name=='EXP002_preformal_backup_'+run.name,'backup location mismatch');pin(dest/'SHA256SUMS',backup['manifest_sha256']);need(backup['files']==manifest_bytes((dest/'SHA256SUMS').read_bytes()),'backup manifest mismatch');verify_dir(dest,backup['files'])
    return out

def freeze(run,reviewpath):
    preflight();run=get_run(run);out=recheck_packet(run);review=read(reviewpath);chosen=validate_review(review,run,out)
    b=read(out/'base_validation.json');need(b['base_sha256']==PINS[BASE] and b['evaluation_plan_sha256']==sha(out/'evaluation_plan.json') and b['mcq']['ARC-Easy']['count']==570,'baseline identity mismatch')
    frozen=run/'frozen';frozen.mkdir();write(frozen/'operator_review.json',review)
    extra_dest=SHARED/('EXP002_preformal_fineweb_backup_'+run.name);extra_dest.mkdir();extra={}
    for v in review['fineweb_text_files']:
        p=Path(v['path']);rel=p.relative_to(DATA).as_posix();need(safe(rel) and rel not in extra,'invalid duplicate FineWeb path');target=extra_dest/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target);pin(target,v['sha256']);extra[rel]=v['sha256']
    write(frozen/'fineweb_backup_receipt.json',{'directory':str(extra_dest),'files':extra,'classification':'same_platform_recovery_copy'});verify_dir(extra_dest,extra)
    gate={'status':'approved_configuration_and_evaluation_plan_NOT_training_authorization','source_commit':COMMIT,'base_sha256':PINS[BASE],'base_fineweb_bpb':chosen['value'],'fineweb_evidence':chosen,'fineweb_text_files':review['fineweb_text_files'],'fineweb_bpb_max':chosen['value']*1.15,'base_arc_easy_validation_accuracy':b['mcq']['ARC-Easy']['accuracy'],'arc_easy_accuracy_min':max(0,b['mcq']['ARC-Easy']['accuracy']-.05),'english_strict_instruction_rate_min':.20,'english_response_language_rate_min':.95,'base_assistant_validation':b['assistant_validation'],'evaluation_plan_sha256':sha(out/'evaluation_plan.json'),'test_set_model_selection':False,'formal_training_authorized':False}
    write(frozen/'quality_gate_frozen.json',gate)
    for stage in STAGES:shutil.copyfile(out/f'{stage}_config.json',frozen/f'{stage}_config.json')
    cfg=read(frozen/'mid_training_config.json');need(cfg['max_steps']==685 and cfg['warmup_steps']==34,'formal schedule mismatch');ckdir=Path(cfg['checkpoint_dir']);need(not ckdir.exists(),'formal output already exists')
    # The first 20 updates are FORMAL training, not part of preflight; never execute here.
    cmd=[str(TRAIN),'-B','-u','-m','torch.distributed.run','--standalone','--nproc-per-node=2','-m','Step06_post_training.post08_post_training','--stage','mid_training','--scope','formal','--parent-stage','base','--parent-checkpoint',str(BASE),'--parent-sha256',PINS[BASE],'--parent-steps','7080','--dataset',str(MID),'--dataset-sha256',MID_SHA,'--config',str(frozen/'mid_training_config.json'),'--num-workers','0']
    write(frozen/'mid_launch_plan.json',{'cwd':str(SOURCE),'environment':{k:v for k,v in env().items() if k in ('HF_ENDPOINT','HF_HUB_OFFLINE','HF_DATASETS_OFFLINE','TRANSFORMERS_OFFLINE','HF_HUB_DISABLE_XET','HF_HUB_DISABLE_TELEMETRY','PYTHONNOUSERSITE','OMP_NUM_THREADS','MKL_NUM_THREADS','CUDA_VISIBLE_DEVICES')},'first20_argv':cmd+['--stop-after-step','20'],'resume_argv_after_separate_step20_review':cmd+['--resume',str(ckdir/'checkpoint_step_20.pt')],'notes':'Do not execute until separate explicit formal-start authorization; resume only after checkpoint identity/step, finite loss, token and memory review. No pilot parent. No max_steps change between pause/resume.'})
    # Generate, but NEVER execute, the first-20-step guarded launch shell.
    q=shlex.quote;impl=out/'implementation.py';verify_cmd=[str(TRAIN),'-I','-B','-u',str(impl),'verify','--run-dir',str(run)]
    lines=['#!/usr/bin/env bash','set -euo pipefail','umask 077','if [[ $# -ne 1 || $1 != --authorize-formal-mid-start ]]; then echo "STOP: separate explicit formal-start authorization required" >&2; exit 2; fi',
           'test ! -e '+q(str(ckdir)), 'test ! -e '+q(str(run/'formal_first20.log')),shlex.join(verify_cmd),
           'unset PET_LOCAL_ADDR GLOO_SOCKET_IFNAME RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT PYTHONPATH PYTHONHOME CUDA_VISIBLE_DEVICES',
           'export HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0,1',
           'cd '+q(str(SOURCE)),shlex.join(cmd+['--stop-after-step','20'])+' 2>&1 | tee '+q(str(run/'formal_first20.log')),'echo FORMAL_MID_STEP20_PAUSED_REVIEW_REQUIRED']
    (frozen/'start_mid_after_authorization.sh').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(frozen/'freeze_receipt.json',{'status':'PREFORMAL_REVIEW_AND_CONFIG_FREEZE_PASS_LAUNCH_AUTHORIZATION_PENDING','review_manifest_sha256':sha(run/'review_manifest.json'),'review_sha256':sha(frozen/'operator_review.json'),'formal_training_authorized':False,'formal_training_started':False,'source_commit':COMMIT,'mid_steps':685,'sft_steps':640})
    entries=make_manifest(frozen);write(frozen/'manifest.json',entries);verify_dir(frozen,entries);export_packet(frozen,'EXP002_preformal_frozen_'+run.name)
    log('FROZEN_DIR='+str(frozen));log('PREFORMAL_REVIEW_AND_CONFIG_FREEZE_PASS_LAUNCH_AUTHORIZATION_PENDING');log('FORMAL_TRAINING_AUTHORIZED=false')

def verify(run):
    preflight();run=get_run(run);out=recheck_packet(run);frozen=run/'frozen';entries=read(frozen/'manifest.json');need(set(make_manifest(frozen,exclude=('manifest.json',)))==set(entries),'frozen manifest coverage');verify_dir(frozen,entries);validate_review(read(frozen/'operator_review.json'),run,out)
    extra=read(frozen/'fineweb_backup_receipt.json');need(Path(extra['directory'])==SHARED/('EXP002_preformal_fineweb_backup_'+run.name),'FineWeb backup path mismatch');verify_dir(Path(extra['directory']),extra['files'])
    r=read(frozen/'freeze_receipt.json');need(r['review_manifest_sha256']==sha(run/'review_manifest.json') and r['formal_training_authorized'] is False and r['formal_training_started'] is False,'freeze receipt invalid')
    log('PRELAUNCH_RECHECK_PASS');log('LAUNCH_PLAN='+str(frozen/'mid_launch_plan.json'));log('FORMAL_TRAINING_AUTHORIZED=false')

def main():
    os.umask(0o077);p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True)
    sub.add_parser('prepare');f=sub.add_parser('freeze');f.add_argument('--run-dir');f.add_argument('--review',required=True);v=sub.add_parser('verify');v.add_argument('--run-dir',required=True);b=sub.add_parser('_baseline');b.add_argument('--packet',type=Path,required=True)
    args=p.parse_args()
    if args.mode=='prepare':prepare()
    elif args.mode=='freeze':freeze(args.run_dir or read(args.review)['run_dir'],args.review)
    elif args.mode=='verify':verify(args.run_dir)
    else:baseline_worker(args.packet)
if __name__=='__main__':main()
