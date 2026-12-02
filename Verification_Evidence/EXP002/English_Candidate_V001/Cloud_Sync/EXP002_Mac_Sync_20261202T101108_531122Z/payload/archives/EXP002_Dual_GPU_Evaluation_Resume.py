#!/usr/bin/env python3
"""Evaluation-only migration: two independent GPU workers, original scoring, resumable sample prefixes.
No training or serving entry. Stop the original controller first; retain its run directory.
"""
import argparse, collections, csv, datetime, fcntl, hashlib, importlib.util, json, math, os, shutil, signal, subprocess, sys, time
from pathlib import Path
from decimal import Decimal

HERE=Path(__file__).resolve()
ORIGINAL='EXP002_Formal_SFT_and_Unified_Evaluation.py'
ORIGINAL_SHA='70a01380c9b2396321b62c23a3c48d95daedeaca18c0c23e2f54d4e82e2b90c1'
FINAL_SHA='9b0aa9d07cd397a83473553d5e4ba315c0ce17590dfe54f5c9edfd1cc8c0c00a'
SOURCE_NAME='20261202T054137_y42celf3'

def need(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def log(*x):print(*x,flush=True)
def stamp():return datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
def load_original():
    p=HERE.parent/ORIGINAL
    need(p.is_file() and sha(p)==ORIGINAL_SHA,'original script identity mismatch')
    spec=importlib.util.spec_from_file_location('original_locked',p);v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v);return v

def prefix(path):
    """Read only newline-terminated records; ignore only an interrupted final line."""
    if not path.is_file():return []
    data=path.read_bytes();lines=data.splitlines(keepends=True)
    if lines and not lines[-1].endswith(b'\n'):lines.pop()
    rows=[]
    for i,line in enumerate(lines):
        try:r=json.loads(line)
        except Exception as ex:raise RuntimeError(f'corrupt complete JSONL line {path}:{i+1}') from ex
        need(isinstance(r,dict),'invalid row '+str(path));rows.append(r)
    return rows

def seed_rows(seeds,name,count,whole_json=False):
    choices=[]
    for root in seeds:
        p=root/name
        if not p.is_file():continue
        rows=json.loads(p.read_text()) if whole_json else prefix(p)
        need(isinstance(rows,list) and len(rows)<=count,'seed count mismatch '+str(p))
        choices.append((len(rows),p,rows))
    if not choices:return [],None
    _,p,rows=max(choices,key=lambda t:t[0]);return rows,p

def line(f,row):
    f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');f.flush()
def sample_indices(n):return {0,n//2,n-1} if n else set()
def close_scores(a,b):return len(a)==len(b) and all(math.isfinite(x) and math.isclose(x,y,rel_tol=1e-5,abs_tol=1e-6) for x,y in zip(a,b))
def generation_equal(a,b):
    # Generation elapsed time is not a model output.
    return a['response']==b['response'] and a['error']==b['error'] and {k:v for k,v in a['metadata'].items() if k!='generation_seconds'}=={k:v for k,v in b['metadata'].items() if k!='generation_seconds'}

def install_resume(v,seeds,provenance):
    original_bpb=v.bpb
    def reuse_record(task,path,count,replayed):
        provenance.append({'task':task,'source':str(path) if path else None,'reused_rows':count,'replay_indices':sorted(replayed),'source_sha256':sha(path) if path else None})
    def mcq(a,out):
        results={}
        for name,source,split,count,kind in v.MCQ:
            rows=v.raw_records(source,split,count);key=name+'_'+kind;old,path=seed_rows(seeds,key+'.jsonl',count);replay=sample_indices(len(old));correct=rot_correct=text_correct=0;hist=collections.Counter();before=collections.Counter(a.audit)
            with (out/(key+'.jsonl')).open('x',encoding='utf-8',buffering=1) as f:
                for i,r in enumerate(rows):
                    if source=='arc':texts=list(r['choices']['text']);gold=list(r['choices']['label']).index(r['answerKey'])
                    else:texts=list(r['choices']);gold=int(r['answer'])
                    v.need(2<=len(texts)<=26 and 0<=gold<len(texts) and isinstance(r['question'],str) and all(isinstance(t,str) and t for t in texts),'MCQ schema invalid')
                    prompt=v.mcq_prompt(r['question'],texts);letters=[' '+chr(65+j) for j in range(len(texts))];rotated=texts[1:]+texts[:1]
                    def calculate():
                        scores=v.options_scores(a,prompt,letters);item={'index':i,'gold':gold,'predicted':v.argmax(scores),'scores':scores,'prompt_sha256':v.digest(prompt.encode())}
                        if kind=='validation':
                            ts=v.options_scores(a,prompt,[' '+t for t in texts]);rs=v.options_scores(a,v.mcq_prompt(r['question'],rotated),letters);item.update(answer_text_scores=ts,answer_text_predicted=v.argmax(ts),rotated_scores=rs,rotated_predicted_original=(v.argmax(rs)+1)%len(texts))
                        return item
                    if i<len(old):
                        item=old[i];need(item['index']==i and item['gold']==gold and item['prompt_sha256']==v.digest(prompt.encode()),'MCQ prefix identity mismatch '+key)
                        fields=[('scores','predicted',False)]
                        if kind=='validation':fields += [('answer_text_scores','answer_text_predicted',False),('rotated_scores','rotated_predicted_original',True)]
                        for sf,pf,rot in fields:
                            s=item[sf];need(len(s)==len(texts) and all(math.isfinite(x) for x in s) and item[pf]==((v.argmax(s)+1)%len(texts) if rot else v.argmax(s)),'MCQ cached score mismatch')
                        if i in replay:
                            fresh=calculate()
                            for sf,pf,_ in fields:need(close_scores(item[sf],fresh[sf]) and item[pf]==fresh[pf],'MCQ spot replay mismatch '+key+':'+str(i))
                        else:
                            # Reconstruct boundary and truncation audit without GPU scoring.
                            pairs=[(prompt,letters)]
                            if kind=='validation':pairs += [(prompt,[' '+t for t in texts]),(v.mcq_prompt(r['question'],rotated),letters)]
                            for p,cs in pairs:
                                for c in cs:
                                    prefix_ids,target=a.encode_pair(p,c);need(len(prefix_ids)+len(target)-1<=a.context,'cached MCQ truncation')
                    else:item=calculate()
                    correct+=item['predicted']==gold;hist[str(item['predicted'])]+=1
                    if kind=='validation':text_correct+=item['answer_text_predicted']==gold;rot_correct+=item['rotated_predicted_original']==gold
                    line(f,item)
                    if (i+1)%250==0:log('MCQ_PROGRESS',key,i+1,count,'reused_prefix',len(old))
            audit=dict(collections.Counter(a.audit)-before);need(audit.get('left_truncated_requests',0)==0,'MCQ truncation')
            results[key]={'count':count,'correct':correct,'accuracy':correct/count,'prediction_histogram':dict(hist),'audit':audit}
            if kind=='validation':results[key].update(answer_text_accuracy=text_correct/count,option_rotation_accuracy=rot_correct/count)
            reuse_record(key,path,len(old),replay);log('MCQ_COMPLETE',key,correct,count)
        return results
    def gsm(a,out):
        records=v.raw_records('gsm','test',1319);old,path=seed_rows(seeds,'gsm8k_test.jsonl',1319);replay=sample_indices(len(old));correct=parsed=0
        with (out/'gsm8k_test.jsonl').open('x',encoding='utf-8',buffering=1) as f:
            for i,r in enumerate(records):
                gold=v.numeric_answer(r['answer']);need(gold is not None,'GSM gold parse failed');messages=[{'role':'user','content':r['question']+'\nSolve the problem and end with #### followed by the final number.'}]
                if i<len(old):
                    g=old[i];need(g['index']==i and g['gold']==gold,'GSM prefix identity mismatch')
                    if i in replay:need(generation_equal(g,v.generate(a,messages,256)),'GSM spot replay mismatch '+str(i))
                else:g=v.generate(a,messages,256)
                pred=v.numeric_answer(g['response']) if not g['error'] else None;ok=pred is not None and Decimal(pred)==Decimal(gold)
                if i<len(old):need(g['parsed']==pred and g['correct']==ok,'GSM cached scoring mismatch')
                correct+=ok;parsed+=pred is not None
                line(f,{'index':i,'gold':gold,'parsed':pred,'correct':ok,'response':g['response'],'metadata':g['metadata'],'error':g['error']})
                if (i+1)%25==0 or i+1==1319:log('GSM8K_PROGRESS',i+1,1319,'reused_prefix',len(old))
        reuse_record('GSM8K_test',path,len(old),replay)
        return {'count':1319,'correct':correct,'accuracy':correct/1319,'parsed':parsed,'max_new_tokens':256}
    def smoke(a,out):
        cases=v.read(v.PACKET/'english_smoke.json');need(len(cases)==40 and all(x['rule']=='strip_exact' for x in cases),'smoke suite mismatch')
        candidates=[]
        for name,whole in [('english_smoke_predictions.json',True),('smoke_progress.jsonl',False)]:
            r,p=seed_rows(seeds,name,120,whole);candidates.append((r,p))
        old,path=max(candidates,key=lambda x:len(x[0]));replay=sample_indices(len(old));allrows=[];results={}
        with (out/'smoke_progress.jsonl').open('x',encoding='utf-8',buffering=1) as f:
            for budget in (64,128,256):
                rows=[]
                for case in cases:
                    i=len(allrows)+len(rows)
                    if i<len(old):
                        r=old[i];need(r['id']==case['id'] and r['expected']==case['expected'] and r['budget']==budget,'smoke prefix identity mismatch')
                        if i in replay:need(generation_equal(r,v.generate(a,case['messages'],budget)),'smoke spot replay mismatch '+str(i))
                        need(r['strict_pass']==v.strict_match(case,r) and r['language_status']==v.language_initial(case,r),'smoke scoring mismatch')
                    else:
                        r=v.generate(a,case['messages'],budget);r.update(id=case['id'],expected=case['expected'],budget=budget,strict_pass=v.strict_match(case,r),language_status=v.language_initial(case,r))
                    rows.append(r);line(f,r)
                allrows.extend(rows);groups={g:sum(r['strict_pass'] for r in rows if r['id'].startswith(g+'_')) for g in ('math','format','history')};counts=collections.Counter(r['language_status'] for r in rows);results[str(budget)]={'count':40,'strict_correct':sum(r['strict_pass'] for r in rows),'strict_rate':sum(r['strict_pass'] for r in rows)/40,'groups_correct':groups,'language_counts':dict(counts)}
                log('ENGLISH_SMOKE_COMPLETE',budget,40)
        reuse_record('english_smoke',path,len(old),replay);v.write(out/'english_smoke_predictions.json',allrows);return results
    # Write provenance before original worker creates its final manifest.
    def gsm_with_provenance(a,out):
        result=gsm(a,out);v.write(out/'prefix_reuse_provenance.json',{'rows':provenance,'fineweb_bpb':'recomputed','assistant_validation':'recomputed','partial_source_trust':'original local run identity plus row checks and fixed spot replay; not full independent recomputation','generation':'unchanged single prompt'});return result
    v.mcq=mcq;v.gsm=gsm_with_provenance;v.smoke=smoke;v.bpb=original_bpb

def checked_result(v,path,model,protocol):
    r=v.verify_worker(path);expected={'own_base':v.BASE_SHA,'new_mid':v.MID_SHA,'new_english_sft':FINAL_SHA,'old_mixed_sft':v.OLD_SHA,'reference_base':v.read(v.REG)['models']['reference_base']['weights']['sha256']}[model]
    need(r['model']==model and r['weights_sha256']==expected and r['protocol_sha256']==sha(protocol) and r['precision']=='fp32_weights_tf32_off','model result identity mismatch '+model)
    return r

def old_processes():
    found=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit() or int(p.name)==os.getpid():continue
        try:argv=(p/'cmdline').read_bytes().split(b'\0')
        except (OSError,PermissionError):continue
        if argv and b'python' in Path(os.fsdecode(argv[0])).name.encode() and any(Path(os.fsdecode(x)).name==ORIGINAL for x in argv[1:] if x):found.append(p.name)
    return found

def worker(v,args):
    need(os.environ.get('CUDA_VISIBLE_DEVICES') in ('0','1'),'worker must see exactly one physical GPU')
    target=Path(args.out);need(not target.exists(),'worker output collision');seeds=[Path(x) for x in args.seed]
    install_resume(v,seeds,[]);v.worker(args.model,target,FINAL_SHA)

def controller(v,args):
    source=Path(args.source_run).resolve();need(source==v.WORKROOT/SOURCE_NAME and source.is_dir(),'unexpected original run directory')
    need(not old_processes(),'original evaluator is still running; Ctrl+C in its terminal and verify GPU idle first')
    lockpath=v.WORKROOT/(SOURCE_NAME+'_dual_gpu.lock')
    with lockpath.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        v.verify_preflight();v.pin(source/'implementation.py',ORIGINAL_SHA);need(v.read(source/'protocol.json')==v.PROTOCOL,'original protocol mismatch');v.pin(v.FINAL,FINAL_SHA)
        receipt=v.read(source/'sft640_receipt.json');need(receipt['status']=='FORMAL_ENGLISH_SFT_640_TECHNICAL_PASS' and receipt['step']==640 and receipt['sha256']==FINAL_SHA and receipt['parent_sha256']==v.MID_SHA and receipt['dataset_sha256']==v.SFT_DS and receipt['config_sha256']==v.PINS[v.FROZEN/'sft_config.json'],'SFT receipt mismatch');v.pin(v.OUT/'training_metrics.csv',sha(source/'sft_training_metrics.csv'))
        b=v.read(source/'same_platform_final_weights_backup.json');need(b['files']=={'mid_step685.pt':v.MID_SHA,'sft_step640.pt':FINAL_SHA},'backup mismatch')
        for n,h in b['files'].items():v.pin(Path(b['directory'])/n,h)
        log('TRAINING_AND_BACKUP_IDENTITY_PASS');log('TRAINING_WILL_NOT_RUN')
        if (source/'manifest.json').exists():
            for m in v.MODELS:checked_result(v,source/m,m,source/'protocol.json')
            log('ORIGINAL_FIVE_MODELS_ALREADY_COMPLETE',source);return
        out=v.WORKROOT/(SOURCE_NAME+'_dual_gpu_v2');log('RUN_DIR='+str(out))
        binding={'original_run':str(source),'original_sha256':ORIGINAL_SHA,'optimized_sha256':sha(HERE),'protocol_sha256':sha(source/'protocol.json'),'final_sha256':FINAL_SHA,'strategy':'two independent single-GPU workers, original FP32 evaluator, prefix replay; no mixed-prompt batch'}
        if not out.exists():
            out.mkdir();v.write(out/'optimization_binding.json',binding)
            for n in ('implementation.py','protocol.json','historical_registry.json','mid685_evidence.tar.gz','sft640_receipt.json','sft_training_metrics.csv','sft_launch.json','formal_sft.log','same_platform_final_weights_backup.json'):
                shutil.copyfile(source/n,out/n)
            shutil.copytree(source/'frozen',out/'frozen');shutil.copytree(source/'sft_technical_evidence',out/'sft_technical_evidence');shutil.copyfile(HERE,out/'optimized_implementation.py')
        else:need(v.read(out/'optimization_binding.json')==binding,'optimized run binding mismatch')
        v.pin(out/'implementation.py',ORIGINAL_SHA);v.pin(out/'optimized_implementation.py',sha(HERE));v.pin(out/'protocol.json',binding['protocol_sha256'])
        if (out/'manifest.json').exists():
            for m in v.MODELS:checked_result(v,out/m,m,out/'protocol.json')
            log('OPTIMIZED_EVALUATION_ALREADY_COMPLETE',out);return
        attempts=out/'attempts';attempts.mkdir(exist_ok=True);pending=[]
        for m in v.MODELS:
            target=out/m;original=source/m
            if (target/'worker_manifest.json').exists():checked_result(v,target,m,out/'protocol.json');log('REUSE_VERIFIED_MODEL',m);continue
            if target.exists():target.rename(attempts/(m+'_'+stamp()))
            if (original/'worker_manifest.json').exists():
                checked_result(v,original,m,source/'protocol.json');shutil.copytree(original,target);checked_result(v,target,m,out/'protocol.json');log('REUSE_ORIGINAL_VERIFIED_MODEL',m);continue
            pending.append(m)
        running={};free=[0,1];failures=[]
        try:
            while pending or running:
                while pending and free and not failures:
                    gpu=free.pop(0);m=pending.pop(0);target=out/m;seeds=[source/m]+sorted(attempts.glob(m+'_*'),reverse=True)
                    argv=[str(v.EVAL),'-I','-B','-u',str(HERE),'_worker','--model',m,'--out',str(target)]
                    for s in seeds:
                        if s.is_dir():argv+=['--seed',str(s)]
                    env=v.env();env['CUDA_VISIBLE_DEVICES']=str(gpu);lf=out/(m+'_evaluation_'+stamp()+'.log');f=lf.open('x',encoding='utf-8')
                    try:p=subprocess.Popen(argv,cwd=v.SOURCE,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                    finally:f.close()
                    running[gpu]=(m,p,lf);log('GPU_WORKER_START',gpu,m,p.pid,lf)
                for gpu,(m,p,lf) in list(running.items()):
                    rc=p.poll()
                    if rc is None:continue
                    del running[gpu];free.append(gpu);free.sort()
                    if rc!=0:failures.append((m,rc,str(lf)));log('WORKER_FAILED',m,rc,lf)
                    else:
                        checked_result(v,out/m,m,out/'protocol.json');log('GPU_WORKER_COMPLETE',gpu,m)
                if failures and not running:raise RuntimeError('workers failed; rerun same command to resume: '+repr(failures))
                if running:
                    for gpu,(m,p,lf) in running.items():
                        with lf.open('rb') as f:f.seek(max(0,lf.stat().st_size-4096));tail=f.read().decode(errors='replace').splitlines()
                        log('HEARTBEAT',gpu,m,tail[-1] if tail else 'loading')
                    time.sleep(15)
        finally:
            # Stop only worker process groups launched by this controller, on Ctrl+C/error.
            for _,p,_ in running.values():
                if p.poll() is None:
                    try:os.killpg(p.pid,signal.SIGTERM)
                    except ProcessLookupError:pass
            for _,p,_ in running.values():
                try:p.wait(timeout=20)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
        v.pin(v.FINAL,FINAL_SHA);v.pin(v.MID,v.MID_SHA);v.import_impl().gpu_idle()
        for m in v.MODELS:checked_result(v,out/m,m,out/'protocol.json')
        v.summarize(out);v.write(out/'manifest.json',{p.relative_to(out).as_posix():v.sha(p) for p in sorted(out.rglob('*')) if p.is_file()});v.export(out,'formal_sft640_dual_gpu_evaluation');log('DUAL_GPU_EVALUATION_COMPLETE');log('SFT_RETRAINED=false');log('SERVING_STARTED=false')

def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='cmd',required=True)
    q=s.add_parser('run');q.add_argument('--source-run',required=True);q.add_argument('--authorize-evaluation-only',action='store_true',required=True)
    q=s.add_parser('_worker');q.add_argument('--model',required=True);q.add_argument('--out',required=True);q.add_argument('--seed',action='append',default=[])
    args=p.parse_args();v=load_original()
    if args.cmd=='_worker':need(args.model in v.MODELS,'bad model');worker(v,args)
    else:controller(v,args)
if __name__=='__main__':main()
