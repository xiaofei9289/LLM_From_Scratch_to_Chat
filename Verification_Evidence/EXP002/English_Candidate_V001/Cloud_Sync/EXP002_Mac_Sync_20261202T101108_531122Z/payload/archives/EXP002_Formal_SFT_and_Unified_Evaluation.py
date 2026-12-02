#!/usr/bin/env python3
"""EXP002 locked SFT + five-model evaluation. No serving, no test-set model selection.
Run with --authorize-formal-sft-and-evaluation; evaluate-only never launches training.
Language rubric requires explicit adjudication of ambiguous outputs; no automatic false pass.
"""
import argparse, csv, datetime, hashlib, json, math, os, re, shutil, subprocess, sys, tarfile, tempfile, unicodedata
from pathlib import Path
from collections import Counter
from decimal import Decimal, InvalidOperation
import importlib.util

DATA=Path('/root/rivermind-data'); SHARED=Path('/root/rivermind-fs')
ROOT=DATA/'post_training/EXP002_english_nanochat_candidate_v001'
RID='20261202T035400_271709Z_ie_58poa'; RUN=ROOT/'preformal_review_runs'/RID; FROZEN=RUN/'frozen'; PACKET=RUN/'review_packet'
IMPL=PACKET/'implementation.py'; SOURCE=ROOT/'source_reacceptance_runs/20261202T030844_912453Z/source'
TRAIN=DATA/'venvs/llm_from_scratch_to_chat/bin/python'; EVAL=DATA/'cloud_acceptance/Stage07_e134f42c611e69eb/run_20261201T011327_161317Z/venvs/eval/bin/python'
READY=ROOT/'runs/20261202T013714_151287Z'; SFT=READY/'sft_assistant_candidate'
BASE=DATA/'experiments/exp002_nanochat_185m/EXP002_formal_001/checkpoints/checkpoint_step_7080.pt'; TOK=BASE.parents[1]/'tokenizer.json'
OLD=DATA/'experiments/exp002_nanochat_185m/EXP002_SFT_formal_001/checkpoints/checkpoint_step_18259.pt'
MID=ROOT/'formal_english_runs'/RID/'mid_training/checkpoints/checkpoint_step_685.pt'; OUT=ROOT/'formal_english_runs'/RID/'sft/checkpoints'; FINAL=OUT/'checkpoint_step_640.pt'
HIST=DATA/'experiments/exp002_evaluation/EXP002_pre_report_all_in_one_v1'; REG=HIST/'03_registry/registry.json'; CORPUS=HIST/'07_bpb_corpus/corpus.json'
MID_EVID=RUN/f'EXP002_formal_mid685_{RID}.tar.gz'; MID_EVID_SHA='4d9b9c9db8cdd04e940672d5c7c65317da65c225b9f2588b2b91bb4c9ade39e4'
BASE_SHA='38ff6101448e614ddf91a85aa04469c7b0eb5534b85c59315301471d9304cf2b'; TOK_SHA='5090cdd4326839d478ad854c0d0eab802cc05a13d7ba03ac3bda1717f2edeb2f'; OLD_SHA='57d6f2bfe20ea5d4d585a14ef9ec930e566e8cb4091f467d0c5d3d649cab0ac4'
MID_SHA='71e2135603464e8702d2f0a2d89ab114472a9ab289df456c118065c6c97b89fc'; MID_DS='1d07085f12dbe8f6d2dd1ceb079d408c17f527894e6c8899570158ad0ca2da6b'; SFT_DS='4198c3c09269641e94107c40f741a904037fd3e2262cb4a23cc53499c9a9ecb2'
PINS={IMPL:'180058ebfe390d19cfcab7adbaa84417ca74148f64add939ff73edc4843afde9',FROZEN/'manifest.json':'380c56cbad1482f8e8e3e08b4d9d487d718b731a32f4e241e8b8715b4db0a6bd',RUN/'review_manifest.json':'1a62cfb6c527804224fd779d5e4fc0a288a86ed145135dae453d186883c36095',FROZEN/'sft_config.json':'5ce736cbd417ebe0591f0acbac2ab870b9d5edc4b77a99890b39f2ae4f0af2dc',MID_EVID:MID_EVID_SHA,BASE:BASE_SHA,MID:MID_SHA,TOK:TOK_SHA,OLD:OLD_SHA,SFT/'manifest.json':SFT_DS,REG:'759102ca00b0f4acb43ce308711c8ee603f3d395eb06053b4c6952bdcbde21f7',CORPUS:'8d0dd43a1bc934a45bf48fd3f4b4deae266ee4d30dc44e859c6242dcc7c23d7f',DATA/'EXP002_Pre_Report_All_In_One.py':'eea8eb8bccefb394a2778978871303acbe6ee04ce826fc944931a559a93ee657'}
MODELS=['own_base','new_mid','new_english_sft','old_mixed_sft','reference_base']
MCQ=[('ARC-Easy','arc','ARC-Easy_validation',570,'validation'),('ARC-Challenge','arc','ARC-Challenge_validation',299,'validation'),('MMLU','mmlu','validation',1531,'validation'),('ARC-Easy','arc','ARC-Easy_test',2376,'test'),('ARC-Challenge','arc','ARC-Challenge_test',1172,'test'),('MMLU','mmlu','test',14042,'test')]
TEMPLATE='messages_v1_system_into_user_assistant_end'; SCRIPT=Path(__file__).resolve(); WORKROOT=RUN/'sft_unified_evaluation_runs'
PROTOCOL={'mcq':'Frozen zero-shot answer-letter protocol, original order, first tie, no truncation; supplemental validation-only answer-text sum and cyclic left rotation by one, mapped back to original labels. Exact full raw pinned parquet splits as preformal baseline.','bpb':'Exact frozen 256 documents; ordinary encoding roundtrip, BOS context, no EOS, 2048 max, FP32, raw UTF-8 bytes. Replay historical Base and reference aggregate within tolerance.','smoke':'Native role template for all five (Base diagnostic, not chat claim); assistant_end stop for all, greedy, budgets 64 primary, 128/256 sensitivity; exact strip + natural stop; language review for ambiguous cases.','gsm8k':'Full 1319 test; native role template; append instruction to end final answer with #### number; greedy 256 tokens; parse last #### numeric answer or standalone final numeric line only; no best-of. Supplemental operational rule fixed before training.','assistant':'Own four models only: exact same encoded SFT val 202, batch4, FP32 TF32 off; reference N/A due to different tokenizer.','gate':'New English SFT only; frozen four thresholds; language bounds / explicit reviewer labels; no test model selection.','exclusions':'HumanEval, ChatCORE, C-Eval, unverified reference chat, SmolTalk test open-ended scoring, Serving not included.'}

def need(ok,msg):
    if not ok: raise RuntimeError(msg)
def log(*args): print(*args,flush=True)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,o):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(o,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def pin(p,h):
    p=Path(p);need(p.is_file() and not p.is_symlink() and sha(p)==h,'identity mismatch '+str(p))
def import_impl():
    pin(IMPL,PINS[IMPL]);spec=importlib.util.spec_from_file_location('preformal_locked',IMPL);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def env():
    e=import_impl().env();e['NVIDIA_TF32_OVERRIDE']='0';return e
def run_cmd(argv,path,extra=None):
    e=env();e.update(extra or {});log('COMMAND',*argv)
    with Path(path).open('x',encoding='utf-8') as f:
        with subprocess.Popen(list(map(str,argv)),cwd=SOURCE,env=e,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as p:
            for line in p.stdout:f.write(line);f.flush();print(line,end='',flush=True)
            need(p.wait()==0,'command failed; retain outputs: '+str(path))
def verify_preflight():
    impl=import_impl();impl.preflight()
    for p,h in PINS.items():pin(p,h)
    impl.verify(RUN)
    # Historical registry hash pins reference weights/config/tokenizer and source revision.
    sys.path.insert(0,str(SOURCE))
    from Evaluation.model_registry import verify_entry
    ref=verify_entry(read(REG),'reference_base');need(ref['repo']=='sh-lee/nanochat-d12-base','reference repo mismatch')
    # Verify the exact reference checkout before committing training resources.
    src=Path(ref['source_dir']).resolve()
    def git(*args):return subprocess.check_output(['git','-C',str(src),*args],text=True).strip()
    need(git('rev-parse','HEAD')==ref['source_revision'] and not git('status','--porcelain','--untracked-files=all'),'reference source identity mismatch')
    cfg=read(FROZEN/'sft_config.json');need(cfg['max_steps']==640 and cfg['warmup_steps']==32 and cfg['micro_batch_size']==4 and cfg['gradient_accumulation_steps']==4 and cfg['learning_rate']==1e-5 and cfg['precision']=='bf16' and Path(cfg['checkpoint_dir'])==OUT,'SFT config mismatch')
    from Step04_training_pipeline.pipeline05_checkpoint import read_parent_checkpoint
    ck,h=read_parent_checkpoint(MID,TOK_SHA,target_stage='sft',parent_stage='mid_training',scope='formal',expected_parent_sha256=MID_SHA,expected_parent_steps=685,expected_parent_dataset_sha256=MID_DS,expected_parent_base_sha256=BASE_SHA,expected_parent_template_version=TEMPLATE)
    need(h==MID_SHA and ck['global_step']==685,'parent invalid');del ck
    log('SFT_PARENT_AND_FROZEN_PROTOCOL_PASS');return ref

def train(out):
    need(not OUT.exists(),'SFT output exists; never overwrite/retrain. Use evaluate-only after completed 640.')
    cmd=[str(TRAIN),'-B','-u','-m','torch.distributed.run','--standalone','--nproc-per-node=2','-m','Step06_post_training.post08_post_training','--stage','sft','--scope','formal','--parent-stage','mid_training','--parent-checkpoint',str(MID),'--parent-sha256',MID_SHA,'--parent-steps','685','--parent-dataset-sha256',MID_DS,'--parent-base-sha256',BASE_SHA,'--dataset',str(SFT),'--dataset-sha256',SFT_DS,'--config',str(FROZEN/'sft_config.json'),'--num-workers','0']
    write(out/'sft_launch.json',{'argv':cmd,'cwd':str(SOURCE),'authorized':True,'no_resume':True,'protocol_sha256':sha(out/'protocol.json')});run_cmd(cmd,out/'formal_sft.log')

def accept_sft(out):
    import torch
    need(FINAL.is_file(),'formal SFT final missing; do not rerun training')
    c=torch.load(FINAL,map_location='cpu',weights_only=True);task=c['task_identity'];cfg=read(FROZEN/'sft_config.json');actual=json.loads(json.dumps(c['training_config']))
    need(c['global_step']==640 and all(actual.get(k)==v for k,v in cfg.items()),'SFT final config/step mismatch')
    expected={'stage':'sft','scope':'formal','objective':'assistant_only','parent_stage':'mid_training','parent_steps':685,'parent_checkpoint_sha256':MID_SHA,'parent_dataset_sha256':MID_DS,'parent_base_sha256':BASE_SHA,'template_version':TEMPLATE,'loss_normalization':'global_token_mean','dp_size':2}
    need(all(task.get(k)==v for k,v in expected.items()),'SFT lineage mismatch');need(c['tokenizer_sha256']==TOK_SHA and c['dataset_sha256']==SFT_DS,'SFT data identity mismatch')
    need(c['optimizers']['adamw']['state'] and len(c['rank_rng_states'])==2 and task.get('optimizer')=='adamw','SFT resume state missing')
    parent=torch.load(MID,map_location='cpu',weights_only=True);need(c['model_config']==parent['model_config'],'SFT architecture mismatch');del parent
    tensors=0
    for n,t in c['model'].items():
        if isinstance(t,torch.Tensor):
            tensors+=1
            if t.is_floating_point():need(torch.isfinite(t).all().item(),'nonfinite model tensor '+n)
    need(tensors>0,'model state missing');del c
    mp=OUT/'training_metrics.csv';rows=list(csv.DictReader(mp.open(newline='')));tr=[r for r in rows if r['event']=='train'];ev=[r for r in rows if r['event']=='eval'];su=[r for r in rows if r['event']=='summary']
    need([int(r['step']) for r in tr]==[1]+list(range(10,641,10)),'unexpected train log nodes');need([int(r['step']) for r in ev]==[100,200,300,400,500,600,640],'unexpected validation nodes');need(len(su)==1 and int(su[0]['step'])==640 and int(su[0]['session_start_step'])==0,'unexpected summary')
    need(sum(int(r['window_steps']) for r in tr)==640,'train window coverage mismatch')
    for r in rows:need(int(r['tokens_seen'])==int(r['step'])*65536,'nominal positions mismatch')
    allocated=max(int(r['peak_allocated_bytes']) for r in rows if r['peak_allocated_bytes']);reserved=max(int(r['peak_reserved_bytes']) for r in rows if r['peak_reserved_bytes']);need(reserved>=allocated>0,'invalid memory metrics')
    for r in tr:
        need(all(math.isfinite(float(r[k])) and float(r[k])>=0 for k in ['train_loss','grad_norm','adamw_lr','step_time_s','tokens_per_s']),'invalid train metrics');need(float(r['train_loss'])>0 and float(r['adamw_lr'])>0 and 0<int(r['supervised_tokens'])<=65536,'invalid supervision')
    for r in ev:need(float(r['val_loss'])>0 and math.isfinite(float(r['perplexity'])) and math.isclose(math.exp(float(r['val_loss'])),float(r['perplexity']),rel_tol=1e-6),'invalid validation metrics')
    need(math.isclose(float(tr[-1]['adamw_lr']),1e-6,rel_tol=1e-6),'final LR mismatch')
    sec=float(su[0]['session_train_s']);need(math.isfinite(sec) and sec>0,'invalid session time')
    h=sha(FINAL);pin(MID,MID_SHA);receipt={'status':'FORMAL_ENGLISH_SFT_640_TECHNICAL_PASS','step':640,'checkpoint':str(FINAL),'sha256':h,'bytes':FINAL.stat().st_size,'parent_sha256':MID_SHA,'dataset_sha256':SFT_DS,'tokenizer_sha256':TOK_SHA,'config_sha256':sha(FROZEN/'sft_config.json'),'task_identity':task,'finite_model_tensors':tensors,'final_train_loss':float(tr[-1]['train_loss']),'final_val_loss':float(ev[-1]['val_loss']),'final_val_ppl':float(ev[-1]['perplexity']),'validation_history':[{k:r[k] for k in ('step','val_loss','perplexity')} for r in ev],'nominal_positions':640*65536,'compute_seconds':sec,'mean_tokens_per_second':640*65536/sec,'peak_allocated_gib':max(int(r['peak_allocated_bytes']) for r in rows if r['peak_allocated_bytes'])/1024**3,'peak_reserved_gib':max(int(r['peak_reserved_bytes']) for r in rows if r['peak_reserved_bytes'])/1024**3}
    write(out/'sft640_receipt.json',receipt);shutil.copyfile(mp,out/'sft_training_metrics.csv');log('FORMAL_ENGLISH_SFT_640_TECHNICAL_PASS',h);return receipt

def raw_records(source,split,count):
    import pyarrow.parquet as pq
    m=read(PACKET/'mirror_manifest.json')[source];records=[]
    for rel in m['splits'][split]:
        e=m['files'][rel];pin(e['path'],e['sha256']);records.extend(pq.read_table(e['path']).to_pylist())
    need(len(records)==count,f'{source}/{split} count mismatch');return records

def own_adapter(path,step,h,stage):
    import torch
    from Evaluation.adapters.mymodel import OwnAdapter
    from Step07_chat.chat01_engine import ChatEngine
    from Step05_inference_pipeline.inference00_config import InferenceConfig
    pin(path,h);c=torch.load(path,map_location='cpu',weights_only=True);mc=c['model_config'];need(c['global_step']==step and c['tokenizer_sha256']==TOK_SHA,'own identity mismatch');del c
    # Base/Mid are not SFT checkpoints. Native-template probing explicitly bypasses only the SFT-only role restriction, not weights checks.
    a=OwnAdapter({'weights':{'path':str(path)},'tokenizer':{'path':str(TOK),'sha256':TOK_SHA},'step':step,'context':2048,'model_config':mc,'stage':'sft' if stage=='sft' else 'base'},'cuda:0')
    if a.chat_engine is None:
        ch=ChatEngine.__new__(ChatEngine);ch.config=InferenceConfig(checkpoint_path=str(path),tokenizer_path=str(TOK),device='cuda:0',greedy=True,max_new_tokens=64,seed=42,use_kv_cache=True);ch.model=a.model;ch.tokenizer=a.tokenizer;ch.checkpoint_step=step;a.chat_engine=ch
    return a

def options_scores(a,prompt,cont):
    """Exact ModelAdapter score for each continuation; share identical one-token prefix forwards."""
    import torch
    pairs=[a.encode_pair(prompt,x) for x in cont];scores=[None]*len(pairs);groups={}
    for i,(prefix,target) in enumerate(pairs):
        need(len(prefix)+len(target)-1<=a.context,'MCQ truncation forbidden')
        if len(target)==1:groups.setdefault(tuple(prefix),[]).append((i,target[0]))
        else:scores[i]=a.score_tokens(prefix,target)[0]
    with torch.inference_mode():
        for prefix,items in groups.items():
            x=torch.tensor([prefix],dtype=torch.long,device=a.device);lp=a.logits(x)[0,-1].float().log_softmax(-1)
            vals=lp[torch.tensor([t for _,t in items],device=a.device)].tolist()
            for (i,_),v in zip(items,vals):scores[i]=v
    need(all(math.isfinite(v) for v in scores),'nonfinite MCQ scores');return scores

def argmax(s):return max(range(len(s)),key=s.__getitem__)
def mcq_prompt(q,choices):return 'Question: '+q+'\n'+'\n'.join(f'{chr(65+i)}. {t}' for i,t in enumerate(choices))+'\nAnswer:'
def mcq(a,out):
    results={}
    for name,source,split,count,kind in MCQ:
        rows=raw_records(source,split,count);key=name+'_'+kind;correct=0;rot_correct=0;text_correct=0;hist=Counter();before=Counter(a.audit)
        with (out/(key+'.jsonl')).open('x',encoding='utf-8') as f:
            for i,r in enumerate(rows):
                if source=='arc':texts=list(r['choices']['text']);gold=list(r['choices']['label']).index(r['answerKey'])
                else:texts=list(r['choices']);gold=int(r['answer'])
                need(2<=len(texts)<=26 and 0<=gold<len(texts) and isinstance(r['question'],str) and all(isinstance(t,str) and t for t in texts),'MCQ schema invalid')
                prompt=mcq_prompt(r['question'],texts);letters=[' '+chr(65+j) for j in range(len(texts))];scores=options_scores(a,prompt,letters);pred=argmax(scores);correct+=pred==gold;hist[str(pred)]+=1
                item={'index':i,'gold':gold,'predicted':pred,'scores':scores,'prompt_sha256':digest(prompt.encode())}
                if kind=='validation':
                    text_scores=options_scores(a,prompt,[' '+t for t in texts]);tp=argmax(text_scores);text_correct+=tp==gold
                    rotated=texts[1:]+texts[:1];rot_scores=options_scores(a,mcq_prompt(r['question'],rotated),letters);rp=(argmax(rot_scores)+1)%len(texts);rot_correct+=rp==gold
                    item.update(answer_text_scores=text_scores,answer_text_predicted=tp,rotated_scores=rot_scores,rotated_predicted_original=rp)
                f.write(json.dumps(item,allow_nan=False)+'\n')
                if (i+1)%250==0:log('MCQ_PROGRESS',key,i+1,count)
        audit=dict(Counter(a.audit)-before);need(audit.get('left_truncated_requests',0)==0,'MCQ truncation')
        results[key]={'count':count,'correct':correct,'accuracy':correct/count,'prediction_histogram':dict(hist),'audit':audit}
        if kind=='validation':results[key].update(answer_text_accuracy=text_correct/count,option_rotation_accuracy=rot_correct/count)
        log('MCQ_COMPLETE',key,correct,count)
    return results

def bpb(a,out):
    docs=read(CORPUS)['documents'];need(len(docs)==256,'BPB document count');rows=[]
    for d in docs:
        text=d['text'];ids=a.encode(text);raw=text.encode();need(ids and len(ids)<=2048 and a.decode(ids)==text and len(raw)==d['utf8_bytes'],'BPB roundtrip/context')
        nll=-a.score_tokens([a.bos],ids)[0];need(math.isfinite(nll) and nll>0,'invalid BPB NLL');rows.append({'line':d['line'],'text_sha256':digest(raw),'utf8_bytes':len(raw),'tokens':len(ids),'nll_nats':nll})
    nbytes=sum(r['utf8_bytes'] for r in rows);need(nbytes==254632,'BPB bytes mismatch');nll=math.fsum(r['nll_nats'] for r in rows);result={'bpb':nll/(math.log(2)*nbytes),'bytes':nbytes,'tokens':sum(r['tokens'] for r in rows),'nll_nats':nll,'corpus_sha256':sha(CORPUS),'rows':rows};write(out/'fineweb_bpb.json',result);return result['bpb']

def generate(a,messages,budget):
    # Failures are recorded in denominator; resource/runtime faults stop entire model evaluation.
    try:
        r=a.chat_turn(messages,budget);meta=r['metadata'];need(meta['dropped_turns']==0,'unexpected context trimming');return {'response':r['response'],'metadata':meta,'error':None}
    except (ValueError,UnicodeError) as ex:return {'response':'','metadata':{},'error':str(ex)}

def strict_match(case,r):
    return not r['error'] and r['metadata'].get('finish_reason')=='stop' and bool(r['response'].strip()) and r['response'].strip()==case['expected']

def language_initial(case,r):
    if r['error'] or not r['response'].strip():return 'fail'
    s=r['response'].strip()
    if case['id'].startswith('math_') and re.fullmatch(r'[+-]?\d+(?:\.\d+)?',s) and s.isascii():return 'pass'
    if s.isascii() and s.casefold()==case['expected'].casefold():return 'pass'
    # Do not equate ASCII or Latin script with English, or infer that all non-Latin text is non-English prose.
    return 'review'

def smoke(a,out):
    cases=read(PACKET/'english_smoke.json');need(len(cases)==40 and all(x['rule']=='strip_exact' for x in cases),'smoke suite mismatch');allrows=[];results={}
    for budget in (64,128,256):
        rows=[]
        for case in cases:
            r=generate(a,case['messages'],budget);r.update(id=case['id'],expected=case['expected'],budget=budget,strict_pass=strict_match(case,r),language_status=language_initial(case,r));rows.append(r)
        allrows.extend(rows);groups={g:sum(r['strict_pass'] for r in rows if r['id'].startswith(g+'_')) for g in ('math','format','history')};counts=Counter(r['language_status'] for r in rows);results[str(budget)]={'count':40,'strict_correct':sum(r['strict_pass'] for r in rows),'strict_rate':sum(r['strict_pass'] for r in rows)/40,'groups_correct':groups,'language_counts':dict(counts)}
    write(out/'english_smoke_predictions.json',allrows);return results

NUM=r'[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?'
def numeric_answer(s):
    matches=re.findall(r'(?m)^\s*####[ \t]*('+NUM+r')[ \t]*$',s)
    if not matches:
        lines=[x.strip() for x in s.splitlines() if x.strip()];matches=[lines[-1]] if lines and re.fullmatch(NUM,lines[-1]) else []
    if not matches:return None
    try:return str(Decimal(matches[-1].replace(',','')).normalize())
    except InvalidOperation:return None

def gsm(a,out):
    records=raw_records('gsm','test',1319);correct=0;parsed=0
    with (out/'gsm8k_test.jsonl').open('x',encoding='utf-8') as f:
        for i,r in enumerate(records):
            gold=numeric_answer(r['answer']);need(gold is not None,'GSM gold parse failed');messages=[{'role':'user','content':r['question']+'\nSolve the problem and end with #### followed by the final number.'}];g=generate(a,messages,256);pred=numeric_answer(g['response']) if not g['error'] else None;ok=pred is not None and Decimal(pred)==Decimal(gold);correct+=ok;parsed+=pred is not None
            f.write(json.dumps({'index':i,'gold':gold,'parsed':pred,'correct':ok,**g},ensure_ascii=False,allow_nan=False)+'\n')
            if (i+1)%100==0:log('GSM8K_PROGRESS',i+1,1319)
    return {'count':1319,'correct':correct,'accuracy':correct/1319,'parsed':parsed,'max_new_tokens':256}

def worker(mid,out,final_sha):
    sys.path.insert(0,str(SOURCE));import torch
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest');need(torch.cuda.is_available(),'CUDA required')
    if mid=='reference_base':
        from Evaluation.model_registry import load_adapter
        pin(REG,PINS[REG]);reg=read(REG);a=load_adapter(reg,'reference_base','cuda:0');a.eos=a.tokenizer.special['<|assistant_end|>'];identity=reg['models']['reference_base'];weights_sha=identity['weights']['sha256']
    else:
        spec={'own_base':(BASE,7080,BASE_SHA,'base'),'new_mid':(MID,685,MID_SHA,'mid_training'),'new_english_sft':(FINAL,640,final_sha,'sft'),'old_mixed_sft':(OLD,18259,OLD_SHA,'sft')}[mid];a=own_adapter(*spec);weights_sha=spec[2];identity={'path':str(spec[0]),'step':spec[1],'stage':spec[3],'tokenizer_sha256':TOK_SHA}
    need(all(p.dtype==torch.float32 for p in a.model.parameters()),'non-FP32 model parameter');a.context=2048
    params=sum(p.numel() for p in a.model.parameters());need(params==(185597952 if mid=='reference_base' else 184830720),'parameter count mismatch')
    out.mkdir();result={'model':mid,'weights_sha256':weights_sha,'identity':identity,'parameters':params,'precision':'fp32_weights_tf32_off','torch_version':str(torch.__version__),'protocol_sha256':sha(out.parent/'protocol.json')}
    if mid!='reference_base':
        from Step04_training_pipeline.pipeline06_evaluator import evaluate
        from Step02_data.data06_data_loader import build_dataloader
        from Step06_post_training.post04_sft_dataset import SFTDataset
        d=SFTDataset(SFT/'val',2048,a.bos,vocab_size=65536);need(len(d)==202,'assistant val count mismatch');m=evaluate(a.model,build_dataloader(d,4),a.device);need(all(math.isfinite(v) and v>0 for v in m.values()),'assistant validation invalid');result['assistant_validation']={**m,'samples':202,'supervised_tokens':69750}
    else:result['assistant_validation']=None
    result['fineweb_bpb']=bpb(a,out);log('BPB_COMPLETE',mid,result['fineweb_bpb'])
    if mid in ('own_base','reference_base','old_mixed_sft'):
        expected={'own_base':0.9820299162917918,'reference_base':0.9427930247189462,'old_mixed_sft':3.117222318542268}[mid]
        need(math.isclose(result['fineweb_bpb'],expected,rel_tol=1e-5,abs_tol=1e-6),'historical BPB replay mismatch; stop for protocol inspection')
    result['mcq']=mcq(a,out)
    if mid=='own_base':
        baseline=read(PACKET/'base_validation.json')
        for k,v in baseline['mcq'].items():need(result['mcq'][k+'_validation']['correct']==v['correct'],'Base MCQ replay mismatch '+k)
        need(math.isclose(result['assistant_validation']['val_loss'],baseline['assistant_validation']['assistant_loss'],rel_tol=1e-5),'Base assistant replay mismatch')
    result['english_smoke']=smoke(a,out);result['gsm8k']=gsm(a,out);result['adapter_audit']=dict(a.audit)
    write(out/'result.json',result);write(out/'worker_manifest.json',{p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()});log('MODEL_EVALUATION_COMPLETE',mid)

def verify_worker(p):
    m=read(p/'worker_manifest.json');need(set(m)=={x.name for x in p.iterdir() if x.is_file() and x.name!='worker_manifest.json'},'worker coverage mismatch')
    for n,h in m.items():need(Path(n).name==n,'bad worker member');pin(p/n,h)
    return read(p/'result.json')

def export(out,tag):
    # Only evidence files, not checkpoint weights. New unique export; never overwrite.
    name=f'EXP002_{tag}_{out.name}.tar.gz';target=SHARED/name;side=SHARED/(name+'.sha256');need(not target.exists() and not side.exists(),'export collision');local=out.parent/name
    with tarfile.open(local,'x:gz') as t:
        for p in sorted(out.rglob('*')):
            if p.is_file():t.add(p,arcname=p.relative_to(out).as_posix(),recursive=False)
    h=sha(local);shutil.copyfile(local,target);pin(target,h);side.write_text(f'{h}  {name}\n');log('EVIDENCE_SHA256='+h);log('DOWNLOAD_FROM_JUICEFS_ROOT='+name);log('DOWNLOAD_FROM_JUICEFS_ROOT='+side.name)

def summarize(out,adjudication=None):
    models={m:verify_worker(out/m) for m in MODELS};gate=read(FROZEN/'quality_gate_frozen.json');pending=[];review=[];table=[];decisions={}
    if adjudication:
        with Path(adjudication).open(newline='',encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                key=(r['model'],r['id']);need(key not in decisions and r['decision'] in ('pass','fail') and r['reason'].strip() and r['response_sha256'],'invalid language adjudication');decisions[key]=r
    used=set()
    for m,v in models.items():
        rows=[r for r in read(out/m/'english_smoke_predictions.json') if r['budget']==64];need(len(rows)==40,'smoke primary count mismatch');counts=Counter()
        for r in rows:
            status=r['language_status'];key=(m,r['id']);rh=digest(r['response'].encode())
            if status=='review':
                if key in decisions:
                    d=decisions[key];need(d['response_sha256']==rh,'language response identity mismatch');status=d['decision'];used.add(key)
                else:pending.append({'model':m,'id':r['id'],'response_sha256':rh,'response':r['response'],'decision':'','reason':''})
            counts[status]+=1;review.append({'model':m,'id':r['id'],'status':status,'response_sha256':rh})
        v['language_primary']={'pass':counts['pass'],'fail':counts['fail'],'pending':counts['review'],'lower_rate':counts['pass']/40,'upper_rate':(counts['pass']+counts['review'])/40}
        table.append({'model':m,'fineweb_bpb':v['fineweb_bpb'],'assistant_loss':None if v['assistant_validation'] is None else v['assistant_validation']['val_loss'],'assistant_ppl':None if v['assistant_validation'] is None else v['assistant_validation']['perplexity'],**{k:x['accuracy'] for k,x in v['mcq'].items()},'gsm8k_test':v['gsm8k']['accuracy'],'english_strict_64':v['english_smoke']['64']['strict_rate'],'english_language_lower':v['language_primary']['lower_rate'],'english_language_upper':v['language_primary']['upper_rate']})
    need(set(decisions)==used,'adjudication includes unknown or automatically classified records')
    v=models['new_english_sft'];l=v['language_primary'];checks={'fineweb_bpb':v['fineweb_bpb']<=gate['fineweb_bpb_max'],'arc_easy_validation':v['mcq']['ARC-Easy_validation']['accuracy']>=gate['arc_easy_accuracy_min'],'english_strict':v['english_smoke']['64']['strict_rate']>=gate['english_strict_instruction_rate_min'],'english_language':True if l['lower_rate']>=gate['english_response_language_rate_min'] else False if l['upper_rate']<gate['english_response_language_rate_min'] else None}
    status='FAIL' if False in checks.values() else 'PENDING_LANGUAGE_REVIEW' if None in checks.values() else 'PASS'
    dest=out/('summary_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'));dest.mkdir();write(dest/'quality_gate_result.json',{'status':status,'checks':checks,'thresholds':gate,'language_review_pending_all_models':len(pending),'test_model_selection':False,'serving_started':False});write(dest/'unified_results.json',models);write(dest/'language_classification.json',review)
    with (dest/'comparison.csv').open('x',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    with (dest/'language_review_pending.csv').open('x',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=['model','id','response_sha256','response','decision','reason']);w.writeheader();w.writerows(pending)
    if adjudication:shutil.copyfile(adjudication,dest/'language_review_completed.csv')
    lines=['# EXP002 unified five-model evaluation','',f'Frozen Quality Gate (new English SFT): **{status}**','', '| Model | FineWeb BPB | ARC-Easy val | ARC-Challenge val | MMLU val | GSM8K test | English strict 64 | English language range |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in table:lines.append(f"| {r['model']} | {r['fineweb_bpb']:.6f} | {r['ARC-Easy_validation']:.2%} | {r['ARC-Challenge_validation']:.2%} | {r['MMLU_validation']:.2%} | {r['gsm8k_test']:.2%} | {r['english_strict_64']:.2%} | {r['english_language_lower']:.2%}–{r['english_language_upper']:.2%} |")
    lines+=['','## Official test splits (not used for model selection)','','| Model | ARC-Easy test | ARC-Challenge test | MMLU test | Assistant loss | Assistant PPL |','|---|---:|---:|---:|---:|---:|']
    for r in table:
        al='N/A' if r['assistant_loss'] is None else f"{r['assistant_loss']:.6f}";ap='N/A' if r['assistant_ppl'] is None else f"{r['assistant_ppl']:.6f}"
        lines.append(f"| {r['model']} | {r['ARC-Easy_test']:.2%} | {r['ARC-Challenge_test']:.2%} | {r['MMLU_test']:.2%} | {al} | {ap} |")
    lines+=['','## New SFT versus Base and old SFT','']
    for key in ('own_base','old_mixed_sft'):
        r=models[key];lines.append(f"- Versus {key}: BPB relative change {(v['fineweb_bpb']/r['fineweb_bpb']-1):+.2%}; ARC-Easy validation delta {(v['mcq']['ARC-Easy_validation']['accuracy']-r['mcq']['ARC-Easy_validation']['accuracy'])*100:+.2f} pp; English strict delta {(v['english_smoke']['64']['strict_rate']-r['english_smoke']['64']['strict_rate'])*100:+.2f} pp.")
    lines+=['','## Frozen gate components','']+[f"- {k}: {'PENDING' if x is None else 'PASS' if x else 'FAIL'}" for k,x in checks.items()]
    lines+=['','Validation diagnostics, full prediction files and all generation budgets: comparison.csv / unified_results.json / model directories.','Reference Assistant PPL is N/A (different tokenizer). Base template probes are diagnostics, not chat-model claims. Language review is not inferred from Latin script. No deployment or test-set model selection.']
    (dest/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');log('FIVE_MODEL_EVALUATION_COMPLETE');log('FINAL_QUALITY_GATE='+status);log('SUMMARY_DIR='+str(dest));log('SERVING_STARTED=false');return dest

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    q=sub.add_parser('run');q.add_argument('--authorize-formal-sft-and-evaluation',action='store_true',required=True)
    q=sub.add_parser('evaluate-only');q.add_argument('--authorize-evaluation',action='store_true',required=True)
    q=sub.add_parser('continue-evaluation');q.add_argument('--authorize-evaluation',action='store_true',required=True);q.add_argument('--run-dir',required=True)
    q=sub.add_parser('finalize-language');q.add_argument('--run-dir',required=True);q.add_argument('--review',required=True)
    q=sub.add_parser('_worker');q.add_argument('--model',choices=MODELS,required=True);q.add_argument('--out',required=True);q.add_argument('--final-sha',required=True)
    args=p.parse_args()
    if args.cmd=='_worker':worker(args.model,Path(args.out),args.final_sha);return
    if args.cmd=='finalize-language':
        out=Path(args.run_dir).resolve();need(out.parent==WORKROOT.resolve() and out.is_dir(),'invalid run dir');pin(FROZEN/'manifest.json',PINS[FROZEN/'manifest.json']);pin(FROZEN/'quality_gate_frozen.json',read(FROZEN/'manifest.json')['quality_gate_frozen.json']);
        for n,h in read(out/'manifest.json').items():
            need(Path(n).as_posix()==n and not Path(n).is_absolute() and '..' not in Path(n).parts,'invalid evidence path');pin(out/n,h)
        dest=summarize(out,args.review);write(dest/'manifest.json',{x.name:sha(x) for x in dest.iterdir() if x.is_file()});export(dest,'unified_language_review');return
    verify_preflight();WORKROOT.mkdir(exist_ok=True)
    continuing=args.cmd=='continue-evaluation'
    if continuing:
        out=Path(args.run_dir).resolve();need(out.parent==WORKROOT.resolve() and out.is_dir(),'invalid existing evaluation run');need(not (out/'manifest.json').exists(),'evaluation already completed; use finalize-language if needed');pin(out/'implementation.py',sha(SCRIPT));need(read(out/'protocol.json')==PROTOCOL,'protocol mismatch')
    else:
        out=Path(tempfile.mkdtemp(prefix=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_'),dir=WORKROOT));write(out/'protocol.json',PROTOCOL);shutil.copyfile(SCRIPT,out/'implementation.py');shutil.copytree(FROZEN,out/'frozen');shutil.copyfile(REG,out/'historical_registry.json');shutil.copyfile(MID_EVID,out/'mid685_evidence.tar.gz')
    log('RUN_DIR='+str(out))
    if args.cmd=='run':train(out)
    if continuing and (out/'sft640_receipt.json').exists():
        receipt=read(out/'sft640_receipt.json');need(receipt['status']=='FORMAL_ENGLISH_SFT_640_TECHNICAL_PASS' and receipt['step']==640 and receipt['parent_sha256']==MID_SHA and receipt['dataset_sha256']==SFT_DS and receipt['config_sha256']==PINS[FROZEN/'sft_config.json'],'SFT receipt identity mismatch');pin(FINAL,receipt['sha256']);pin(OUT/'training_metrics.csv',sha(out/'sft_training_metrics.csv'))
    else:receipt=accept_sft(out)
    import_impl().gpu_idle();final_sha=receipt['sha256']
    # Back up final SFT and Mid before evaluation; no retention changes or deletion.
    backup=SHARED/f'EXP002_formal_mid_sft_recovery_{out.name}'
    bp=out/'same_platform_final_weights_backup.json'
    expected={'mid_step685.pt':MID_SHA,'sft_step640.pt':final_sha}
    if bp.exists():
        b=read(bp);need(Path(b['directory'])==backup and b['files']==expected,'backup receipt mismatch')
        for n,h in expected.items():pin(backup/n,h)
    else:
        backup.mkdir(exist_ok=True)
        for src,h in ((MID,MID_SHA),(FINAL,final_sha)):
            dest=backup/('mid_step685.pt' if src==MID else 'sft_step640.pt')
            if not dest.exists():shutil.copyfile(src,dest)
            pin(dest,h)
        write(bp,{'directory':str(backup),'files':expected,'classification':'same_platform_recovery_copy'})
    log('MID_SFT_BACKUP_READBACK_PASS')
    # Export technical SFT evidence before potentially long evaluation.
    tech=out/'sft_technical_evidence'
    if not tech.exists():
        tech.mkdir()
        for n in ('sft640_receipt.json','sft_training_metrics.csv','sft_launch.json','formal_sft.log','same_platform_final_weights_backup.json','protocol.json'):
            if (out/n).is_file():shutil.copyfile(out/n,tech/n)
        shutil.copytree(FROZEN,tech/'frozen');write(tech/'manifest.json',{p.relative_to(tech).as_posix():sha(p) for p in tech.rglob('*') if p.is_file()});export(tech,'formal_sft640_technical_'+out.name)
    for m in MODELS:
        target=out/m; logfile=out/(m+'_evaluation.log')
        if (target/'worker_manifest.json').exists():
            r=verify_worker(target);need(r['model']==m and r['protocol_sha256']==sha(out/'protocol.json') and r['weights_sha256']=={'own_base':BASE_SHA,'new_mid':MID_SHA,'new_english_sft':final_sha,'old_mixed_sft':OLD_SHA,'reference_base':read(REG)['models']['reference_base']['weights']['sha256']}[m],'completed model identity mismatch');log('REUSE_VERIFIED_MODEL',m);continue
        stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        if target.exists():target.rename(out/(m+'_incomplete_'+stamp))
        if logfile.exists():logfile.rename(out/(m+'_incomplete_'+stamp+'.log'))
        run_cmd([str(EVAL),'-I','-B','-u',str(SCRIPT),'_worker','--model',m,'--out',str(target),'--final-sha',final_sha],logfile,{'CUDA_VISIBLE_DEVICES':'0'});verify_worker(target)
    pin(FINAL,final_sha);pin(MID,MID_SHA);import_impl().gpu_idle();summarize(out);write(out/'manifest.json',{p.relative_to(out).as_posix():sha(p) for p in sorted(out.rglob('*')) if p.is_file()});export(out,'formal_sft640_unified_evaluation');log('FORMAL_SFT_AND_EVALUATION_COMMAND_COMPLETE')

if __name__=='__main__':main()
