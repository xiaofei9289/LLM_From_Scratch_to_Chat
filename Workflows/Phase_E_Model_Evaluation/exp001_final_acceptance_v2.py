#!/usr/bin/env python3
"""EXP001 remaining evaluation/serving orchestrator, Python 3.12. No training or dependency changes."""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import os
import re
from pathlib import Path
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import time
import traceback
import urllib.error
import urllib.request
import zipfile

BASE = Path('/root/rivermind-data')
ROOT = None  # bound to an explicitly verified maintenance release
EVAL = BASE/'venvs/llm-evaluation/bin/python'
SERVE = BASE/'venvs/llm_serving/bin/python'
TRAIN = BASE/'venvs/llm_from_scratch_to_chat/bin/python'
VER = BASE/'sft_verification'
RELEASE = ZIP = COMMIT = RELEASE_SHA = None
LEGACY_COMMIT = 'aa5c2c669255db7371e2aaaeef21831be4ddcc2d'
IDENTITY_SHA = '9f3cbd03e0ff1e2952a3e55a8fafea276900f4e13fff8c2d00c95ed0f5392a6a'
IDENTITY = BASE/'EXP001_Reference_Official_Identity.json'
# Supplemental official API identity; keep original identity extract unchanged.
TEMPLATE_REVISION = 'd18103e50a735dfb8ab801183be734bc635dfc22'
TEMPLATE_REPO = 'jingyaogong/MiniMind2'
TEMPLATE_ITEM = {'filename':'chat_template.jinja','size':3342,'git_blob_id':'9221c1f375ed33d5f52d12d8d7bd774247ab44be'}
TEMPLATE_SOURCE = 'https://huggingface.co/api/models/jingyaogong/MiniMind2/revision/'+TEMPLATE_REVISION+'?blobs=True'
STAGING = BASE/'exp001_reference_staging'
RUNS = BASE/'experiments/exp001_minimind_104m'
BASECKPT = RUNS/'EXP001_B0614_formal_001/checkpoints/checkpoint_step_10705.pt'
SFT = RUNS/'EXP001_SFT_formal_001/checkpoints/checkpoint_step_18262.pt'
TOK = BASE/'b08_exp001/results/run_tokenizer.json'
LEGACY = VER/'EXP001_Legacy_Acceptance_20261128T075240Z'
JOINT = VER/'C09_D06_Joint_v2_20261128T075250Z/20261128T075252_874472Z'
C09_ARCHIVE = VER/'EXP001_C09_D06_Final_Evidence_20261128.tar.gz'
CPU_F = VER/'Phase_F_Deployment/20261128T073946_565222Z'
PROFILE = None
E = 'Workflows.Phase_E_Model_Evaluation.'
F = 'Workflows.Phase_F_Deployment.'
MODEL = 'exp001-sft-104m'


def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def require(ok, message):
    if not ok: raise RuntimeError(message)


def check(p, expected):
    require(Path(p).is_file() and sha(p)==expected, f'Asset SHA256 mismatch: {p}')


def load(p): return json.loads(Path(p).read_text(encoding='utf-8'))


def write(p, value):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f: json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False); f.write('\n')


def utc(): return dt.datetime.now(dt.timezone.utc).isoformat()


def stamp(): return dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')


def copy_checked(p,dst):
    p=Path(p); dst=Path(dst); dst.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(p,dst); check(dst,sha(p))


def verify_manifest(directory, name):
    for line in (directory/name).read_text().splitlines():
        h,n=line.split(maxsplit=1); n=n.lstrip('*')
        require(Path(n).name==n, 'Unexpected manifest path')
        check(directory/n,h)


def idle():
    p=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
    require(not p or p=='No running processes found','GPU compute process present: '+p)


def fetch_reference(out):
    # No network or mutable-main fallback. Identity extract is separately hash-pinned.
    check(IDENTITY,IDENTITY_SHA); identity=load(IDENTITY)
    ref=load(PROFILE)['expected']['reference_base']; w,t=identity['weights'],identity['tokenizer']
    require((w['repository'],w['revision'],w['filename'])==(ref['weights_repo'],ref['weights_revision'],'full_sft_768.pth'),'Weight identity/profile mismatch')
    require((t['repository'],t['revision'])==(ref['tokenizer_repo'],ref['used_tokenizer_revision']),'Tokenizer identity/profile mismatch')
    def local(repo,rev,item,weight=False):
        name=item['filename']; p=STAGING/name
        require(p.is_file() and not p.is_symlink() and p.stat().st_size==item['size'],'Missing or wrong-sized staged asset: '+name)
        if weight: check(p,item['sha256'])
        else:
            data=p.read_bytes(); oid=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
            require(oid==item['git_blob_id'],'Official Git blob mismatch: '+name)
        dest=BASE/'b09_exp001/reference/verified_reference_chat'/repo.replace('/','--')/rev/name
        dest.parent.mkdir(parents=True,exist_ok=True); h=sha(p)
        if not dest.exists():
            temp=dest.with_name('.'+name+'.'+secrets.token_hex(8)+'.tmp')
            try:
                shutil.copy2(p,temp); check(temp,h)
                try: os.link(temp,dest)
                except FileExistsError: pass
            finally: temp.unlink(missing_ok=True)
        require(not dest.is_symlink(),'Reference destination must not be symlink'); check(dest,h)
        return {'repo':repo,'revision':rev,'filename':name,'path':str(dest),'sha256':h,'size':item['size'],'official_lfs_sha256':item.get('sha256'),'official_blob_id':item.get('git_blob_id'),'staging_path':str(p)}
    weight=local(w['repository'],w['revision'],w,True)
    require({i['filename'] for i in t['files']}=={'tokenizer.json','tokenizer_config.json'} and len(t['files'])==2,'Tokenizer file list mismatch')
    files={i['filename']:local(t['repository'],t['revision'],i) for i in t['files']}
    tok=files['tokenizer.json'];config=files['tokenizer_config.json']
    require((t['repository'],t['revision'])==(TEMPLATE_REPO,TEMPLATE_REVISION),'Official template repository/revision mismatch')
    template=local(t['repository'],t['revision'],TEMPLATE_ITEM)
    check(tok['path'],ref['tokenizer_sha256']);check(ref['tokenizer_path'],tok['sha256'])
    from Evaluation.chat_template import read_native_template
    read_native_template(template['path'])
    write(out,{'status':'PINNED_OFFICIAL_METADATA_VERIFIED_LOADING_PENDING','identity_extract_sha256':IDENTITY_SHA,'identity_extract':identity,'weight':weight,'tokenizer':tok,'tokenizer_config':config,'template':template,'supplemental_official_template_identity':{**TEMPLATE_ITEM,'repository':TEMPLATE_REPO,'revision':TEMPLATE_REVISION,'source_url':TEMPLATE_SOURCE},'note':'Reviewed official API field extract, not a signed attestation. Local mirror assets rechecked; no network used.'})


def verify_resume(directory):
    """Check complete prior archive and live file manifest. Never repair old artifacts."""
    directory=directory.resolve(); require(directory.parent==VER.resolve() and directory.name.startswith('EXP001_Final_Acceptance_v3_'),'Resume only from a v3 evidence directory')
    archive=directory.with_suffix('.tar.gz'); verify_manifest(VER,directory.name+'.sha256')
    manifest=directory/'SHA256SUMS.txt'; paths={}
    for line in manifest.read_text().splitlines():
        h,n=line.split(maxsplit=1); rel=Path(n)
        require(not rel.is_absolute() and '..' not in rel.parts and n not in paths,'Unsafe resume member')
        file=directory/rel; require(file.resolve().is_relative_to(directory) and not file.is_symlink(),'Unsafe resume path');check(file,h);paths[n]=h
    require(set(paths)=={p.relative_to(directory).as_posix() for p in directory.rglob('*') if p.is_file() and p!=manifest},'Resume manifest incomplete')
    expected={directory.name+'/'+n:h for n,h in paths.items()};expected[directory.name+'/SHA256SUMS.txt']=sha(manifest)
    with tarfile.open(archive,'r:gz') as t:
        seen=set()
        for m in t:
            if m.isdir():continue
            require(m.isfile() and m.name in expected and m.name not in seen,'Unexpected resume archive member')
            require(hashlib.sha256(t.extractfile(m).read()).hexdigest()==expected[m.name],'Resume archive differs');seen.add(m.name)
        require(seen==set(expected),'Resume archive incomplete')
    return load(directory/'summary.json')


class Runner:
    def __init__(self,args):
        self.args=args; self.out=VER/('EXP001_Final_Acceptance_v3_'+stamp()); self.out.mkdir(parents=True)
        self.logs=self.out/'logs'; self.logs.mkdir()
        self.steps={}; self.failures=[]; self.e_status='NOT_RUN'; self.f_status='NOT_RUN'; self.missing=[]; self.server=None; self.reused={}; self.prior=None
        copy_checked(Path(__file__).resolve(),self.out/'orchestrator.py')
        self.env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',HF_HOME=str(BASE/'hf_evaluation_cache'),HF_HUB_DISABLE_TELEMETRY='1',HF_HUB_ETAG_TIMEOUT='30',HF_HUB_DOWNLOAD_TIMEOUT='90',TOKENIZERS_PARALLELISM='false',HF_HUB_DISABLE_IMPLICIT_TOKEN='1')
        self.env.pop('UV_PROJECT_ENVIRONMENT',None); self.env.pop('LLM_SERVING_API_KEY',None)
        self.env['NO_PROXY']='127.0.0.1,localhost'; self.env['no_proxy']='127.0.0.1,localhost'
        # Avoid interactive authentication; no credential material is written to evidence.
        self.env.pop('HF_TOKEN',None); self.env.pop('HUGGING_FACE_HUB_TOKEN',None)
    def log(self,s): print(s,flush=True)
    def run(self,name,cmd,*,gpu=None,env=None,timeout=None,optional=False):
        require(name not in self.steps,'Duplicate stage '+name)
        cmd=[str(x) for x in cmd]; environ=dict(self.env)
        if gpu is not None: environ['CUDA_VISIBLE_DEVICES']=gpu
        if env: environ.update(env)
        log=self.logs/(name+'.log'); start=utc(); self.log('\n===== '+name+' =====')
        rc=None; error=None
        try:
            # Logs persist immediately; stage stdout is not buffered in memory.
            with log.open('x') as f:
                p=subprocess.Popen(cmd,cwd=ROOT,env=environ,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                try:
                    began=time.monotonic()
                    while True:
                        remaining=None if timeout is None else timeout-(time.monotonic()-began)
                        if remaining is not None and remaining<=0: raise subprocess.TimeoutExpired(cmd,timeout)
                        try:
                            rc=p.wait(timeout=30 if remaining is None else min(30,remaining)); break
                        except subprocess.TimeoutExpired:
                            self.log(f'{name}: running; log: {log}')
                except BaseException:
                    if p.poll() is None:
                        os.killpg(p.pid,signal.SIGTERM)
                        try: p.wait(15)
                        except subprocess.TimeoutExpired: os.killpg(p.pid,signal.SIGKILL); p.wait()
                    raise
            if rc: error=f'exit={rc}'
        except (OSError,subprocess.TimeoutExpired) as exc: error=type(exc).__name__+': '+str(exc)
        self.steps[name]={'status':'PASS' if rc==0 and not error else 'FAIL','started':start,'finished':utc(),'returncode':rc,'log':str(log.relative_to(self.out)),'error':error,'optional':optional}
        if log.exists():
            with log.open('r',errors='replace') as f: tail=f.readlines()[-12:]
            for line in tail: print(line.rstrip(),flush=True)
        if error:
            if not optional: self.failures.append(name)
            self.log(f'{name}: FAIL ({error}); full log: {log}')
            return False
        self.log(f'{name}: PASS'); return True
    def must(self,*a,**k): require(self.run(*a,**k),'Required stage failed: '+a[0])
    def preflight(self):
        require(ROOT.resolve()==RELEASE/'LLM_From_Scratch_to_Chat','Unexpected source target')
        require(COMMIT!=LEGACY_COMMIT,'Maintenance v3 release must differ from historical commit')
        require((RELEASE/'RELEASE_COMMIT.txt').read_text().strip()==COMMIT,'Release commit mismatch')
        check(ZIP,RELEASE_SHA)
        # Verify deployed bytes of every archived source member, not only the ZIP sidecar.
        with zipfile.ZipFile(ZIP) as z:
            count=0; archived=set()
            for i in z.infolist():
                if i.is_dir(): continue
                prefix='LLM_From_Scratch_to_Chat/'
                require(i.filename.startswith(prefix),'Unexpected release member')
                rel=Path(i.filename[len(prefix):]); require(not rel.is_absolute() and '..' not in rel.parts,'Unsafe release member')
                dest=ROOT/rel; require(dest.resolve().is_relative_to(ROOT.resolve()),'Release member escapes root')
                require(dest.is_file() and not dest.is_symlink() and sha(dest)==hashlib.sha256(z.read(i)).hexdigest(),f'Deployed file differs: {rel}')
                count+=1; archived.add(rel.as_posix())
        relevant=[d for d in ROOT.iterdir() if d.is_dir() and (d.name.startswith('Step') or d.name in ('Evaluation','Serving','Workflows','Experiment_Settings','Test'))]
        extras=[str(p.relative_to(ROOT)) for d in relevant for p in d.rglob('*.py') if str(p.relative_to(ROOT)) not in archived]
        require(not extras,'Untracked Python files in released module tree: '+str(extras))
        for py in (TRAIN,EVAL,SERVE): require(py.is_file() and os.access(py,os.X_OK),f'Missing environment: {py}')
        ref=load(PROFILE)['expected']['reference_base']; profile=load(PROFILE)['expected']
        check(BASECKPT,profile['own_base']['weights_sha256']); check(SFT,profile['own_sft']['weights_sha256']); check(TOK,profile['own_sft']['tokenizer_sha256'])
        for k,h in [('weights_path','weight_sha256'),('tokenizer_path','tokenizer_sha256'),('config_path','config_sha256')]:check(ref[k],ref[h])
        verify_manifest(LEGACY,'SHA256SUMS'); legacy=load(LEGACY/'legacy_acceptance.json')
        require(legacy['historical_source_status']=='UNRECOVERED' and legacy['matches_training_plan'] is False and legacy['maintenance_commit']==LEGACY_COMMIT and set(legacy['authorized_scope'])=={'C09.03','D06'},'Unexpected prior legacy evidence')
        # Archive is independently checksummed; verify the live report against the archived bytes.
        verify_manifest(VER,C09_ARCHIVE.name.removesuffix('.tar.gz')+'.sha256')
        with tarfile.open(C09_ARCHIVE,'r:gz') as t:
            for i in t:
                if not i.isfile(): continue
                rel=Path(i.name); require(not rel.is_absolute() and '..' not in rel.parts,'Unsafe evidence member')
                data=t.extractfile(i).read(); p=VER/rel
                require(p.is_file() and sha(p)==hashlib.sha256(data).hexdigest(),f'Live evidence differs from archive: {rel}')
        report=load(JOINT/'report.json'); require(report['status']=='C09_D06_INTERFACE_PASS_AUTOMATED_EVALUATION_COMPLETE' and report['interface']['passed'] and report['completed_cases']==100 and report['metrics']['overall']['turns']==120 and report['checkpoint_sha256']==profile['own_sft']['weights_sha256'] and report['prompts_sha256']=='03cbff58f75d6291d2565ba14c0d06b10977690d1604b13103e888376c3b7f3a','Joint report mismatch')
        for name in ('report.json','pytest.log','pytest.xml'):
            copy_checked(CPU_F/name,self.out/'prior_serving_cpu'/name)
        require(load(CPU_F/'report.json')['status']=='F_CPU_PASS_GPU_PENDING','Prior CPU acceptance invalid')
        copy_checked(C09_ARCHIVE,self.out/'prior_C09_D06'/C09_ARCHIVE.name)
        copy_checked(VER/(C09_ARCHIVE.name.removesuffix('.tar.gz')+'.sha256'),self.out/'prior_C09_D06'/(C09_ARCHIVE.name.removesuffix('.tar.gz')+'.sha256'))
        for name in ('legacy_acceptance.json','source_identity.json','SHA256SUMS'):
            copy_checked(LEGACY/name,self.out/'historical_source'/name)
        self.must('gpu_inventory',['nvidia-smi'])
        idle(); require(shutil.disk_usage(BASE).free>8*1024**3,'Less than 8 GiB free on persistent data disk')
        for name,py in [('evaluation',EVAL),('serving',SERVE)]:
            self.must(name+'_gpu_probe',[py,'-c','import torch; assert torch.cuda.is_available() and torch.cuda.device_count()==2; print(torch.__version__,torch.version.cuda,[torch.cuda.get_device_name(i) for i in range(2)])'],gpu='0,1')
        for name,py in [('training',TRAIN),('evaluation',EVAL),('serving',SERVE)]:
            self.must(name+'_freeze',['uv','pip','freeze','--python',py])
            self.must(name+'_pip_check',['uv','pip','check','--python',py])
        write(self.out/'authorization.json',{'recorded_at':utc(),'scope':['E01','E02','E03','E04','E05','E06','F_real_GPU_smoke','F_private_HTTP_benchmark'],'historical_source_status':'UNRECOVERED','legacy_authorization_sha256':sha(LEGACY/'legacy_acceptance.json'),'operator_flags':{'authorize_e_f':self.args.authorize_e_f,'idle_confirmed':self.args.idle_confirmed,'allow_partial_reference':False},'release_commit':COMMIT,'release_sha256':RELEASE_SHA,'verified_release_files':count,'no_retraining':True,'no_production_authorization':True,'follows_existing_frozen_strict_scoring':True})
        # An audit listing, NOT a new semantic score or modified v2 result.
        with (self.out/'C09_response_audit.jsonl').open('x',encoding='utf-8') as f:
            for line in (JOINT/'automatic_scores.jsonl').read_text().splitlines():
                row=json.loads(line); f.write(json.dumps({'case_id':row['case_id'],'group':row['group'],'turn':row['turn'],'response':row['response'],'strict_pass':row['passed'],'checks':row['checks'],'finish_reason':(row.get('metadata') or {}).get('finish_reason')},ensure_ascii=False)+'\n')
        write(self.out/'C09_preserved_metrics.json',{'metrics':report['metrics'],'interface':report['interface'],'note':'Original strict scores; response format can differ from semantic correctness. No new semantic score inferred.'})
        # Exact runtime identity for conservative E-stage recovery; F is never reused.
        hardware=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name,driver_version','--format=csv,noheader'],text=True).strip()
        fingerprint={'release_commit':COMMIT,'release_sha256':RELEASE_SHA,'orchestrator_sha256':sha(__file__),'gpu_inventory':hardware,'evaluation_freeze_sha256':sha(self.logs/'evaluation_freeze.log'),'serving_freeze_sha256':sha(self.logs/'serving_freeze.log'),'evaluation_python':str(EVAL.resolve()),'serving_python':str(SERVE.resolve())}
        write(self.out/'runtime_identity.json',fingerprint)
        if self.args.resume_from:
            d=self.args.resume_from.resolve(); summary=verify_resume(d)
            require(load(d/'runtime_identity.json')==fingerprint,'Resume runtime/release identity differs; rerun without --resume-from')
            self.prior=(d,summary); self.log('Verified previous v3 archive for compatible condition reuse')
        self.log('PREFLIGHT_AND_LEGACY_SCOPE_RECORDED')
    def phase_e(self):
        self.e_status='E_STARTED_INCOMPLETE'
        work=self.out/'Phase_E'; work.mkdir(); P=work/'protocol.json'; R=work/'model_registry.json'; ref=load(PROFILE)['expected']['reference_base']
        # First bind actual staged files and strict-load all four models; capacity before E01.
        reference=work/'reference_chat_provenance.json'; fetch_reference(reference)
        copy_checked(IDENTITY,self.out/'reference_official_identity.json')
        info=load(reference);w,t=info['weight'],info['template']
        chat_args=['--chat',w['path'],'--chat-sha',w['sha256'],'--chat-revision',w['revision'],'--chat-template',t['path'],'--chat-template-sha',t['sha256']]
        base_args=[EVAL,'-m',E+'workflow02_reference_models','--base',BASECKPT,'--sft',SFT,'--tokenizer',TOK,'--reference-base',ref['weights_path'],'--reference-tokenizer',ref['tokenizer_path'],'--reference-config',ref['config_path'],'--smoke-device','cuda:0']
        self.must('E02_full',base_args+chat_args+['--output',R],gpu='0')
        registry=load(R); models=list(('own_base','reference_base','own_sft','reference_chat'))
        require(all(registry['models'][m].get('status')!='unavailable' for m in models) and set(registry['loading_smoke'])==set(models),'Full four-model loading required')
        require(registry['loading_smoke']['reference_chat'].get('native_chat_smoke',{}).get('passed') is True,'Reference native chat smoke required')
        self.must('E00_capacity',[EVAL,'-m',E+'workflow00_benchmark_capacity','--registry',R,'--output',work/'capacity.json'],gpu='0')
        self.must('E01',[EVAL,'-m',E+'workflow01_freeze_protocol','--output',P],gpu='0')
        outputs=[]; compatible=False
        if self.prior:
            d,summary=self.prior; old=d/'Phase_E'
            compatible=all((old/n).is_file() and sha(old/n)==sha(work/n) for n in ('protocol.json','model_registry.json','capacity.json'))
            if not compatible:self.log('Previous protocol/registry/capacity bytes differ; no condition reused')
        def condition(name,cmd,file):
            if compatible:
                prior_file=old/file.name; status=summary['stages'].get(name,{}).get('status')
                if status=='PASS' and prior_file.is_file():
                    copy_checked(prior_file,file); self.reused[name]={'source':str(prior_file),'sha256':sha(file)}
                    self.steps[name]={'status':'PASS','reused':True,'source':str(prior_file)}; outputs.append(file);self.log(name+': REUSED (exact v3 identities)');return
            ok=self.run(name,cmd+['--output',file],gpu='0')
            if ok and file.is_file(): outputs.append(file)
            elif ok: self.failures.append(name+'_missing_output')
        # Reuse the recorded native result; this checks exact protocol, scores and identities.
        condition('E04_native_own_sft',[EVAL,'-m',E+'workflow04_evaluate_chat','--registry',R,'--model-id','own_sft','--mode','native_chat','--joint-run',JOINT],work/'native_own_sft.json')
        for m in models:
            condition('E03_'+m,[EVAL,'-m',E+'workflow03_evaluate_base','--protocol',P,'--registry',R,'--model-id',m,'--device','cuda:0'],work/f'standard_{m}.json')
        for m in ('own_base','own_sft'):
            condition('E04_plain_'+m,[EVAL,'-m',E+'workflow04_evaluate_chat','--registry',R,'--model-id',m,'--mode','plain_text','--device','cuda:0'],work/f'plain_{m}.json')
        condition('E04_native_reference_chat',[EVAL,'-m',E+'workflow04_evaluate_chat','--registry',R,'--model-id','reference_chat','--mode','native_chat','--device','cuda:0'],work/'native_reference_chat.json')
        for m in models:
            idle()
            condition('E05_'+m,[EVAL,'-m',E+'workflow05_benchmark_inference','--protocol',P,'--registry',R,'--model-id',m,'--device','cuda:0','--idle-confirmed'],work/f'engine_{m}.json')
        capacity=load(work/'capacity.json')
        require(capacity['status']=='BENCHMARK_ALL_MODEL_CAPACITY_PASS' and capacity['registry_sha256']==sha(R) and capacity['shared_sha256']==load(P)['shared_sha256'],'Capacity/protocol identity mismatch')
        for m in models:
            path=work/f'engine_{m}.json'
            if path not in outputs:continue
            fields=('kind','label','prompt_tokens','output_budget')
            require([tuple(r[k] for k in fields) for r in load(path)['rows']]==[tuple(r[k] for k in fields) for r in capacity['models'][m]],'Engine/capacity rows differ: '+m)
        final=work/'final_report'; self.must('E06',[EVAL,'-m',E+'workflow06_report','--protocol',P,'--registry',R,'--artifacts',*outputs,'--output-dir',final],gpu='')
        verify_manifest(final,'SHA256SUMS.txt'); report=load(final/'report.json'); self.e_status=report['status']; self.missing=report['missing']
        self.log(f'Phase E: {self.e_status}; missing={self.missing}')
        require(self.e_status=='E_AUTOMATED_EVALUATION_COMPLETE' and not self.missing,'All 12 conditions required; F not launched')
        require(not self.failures,'Failed evaluation stages; F not launched')
        return R
    def wire(self,port,workers,key):
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({})); url=f'http://127.0.0.1:{port}'
        def request(path,payload=None,auth=True):
            headers={'Authorization':'Bearer '+key} if auth else {}
            data=None
            if payload is not None: headers['Content-Type']='application/json'; data=json.dumps(payload).encode()
            with opener.open(urllib.request.Request(url+path,data=data,headers=headers),timeout=150) as r: return r.status,r.read()
        def obj(path,payload=None,auth=True): return json.loads(request(path,payload,auth)[1])
        ready=obj('/readyz'); require(ready['ready'] and ready['workers']==workers and not ready['busy'] and not ready['waiting'],'Wrong or busy server')
        require(obj('/healthz')['status']=='ok','Health check failed')
        require(obj('/v1/models')['data'][0]['id']==MODEL,'Wrong model')
        try: obj('/v1/models',auth=False)
        except urllib.error.HTTPError as exc: require(exc.code==401,'Expected authentication failure')
        else: raise RuntimeError('Unauthenticated models endpoint accepted')
        for p in ('/','/static/app.js','/static/style.css'): require(request(p)[0]==200,'Static UI asset inaccessible')
        payload={'model':MODEL,'messages':[{'role':'user','content':'你好，请简短回答。'}],'temperature':0,'max_tokens':16,'seed':42,'stream':False}
        plain=obj('/v1/chat/completions',payload)
        raw=request('/v1/chat/completions',dict(payload,stream=True,stream_options={'include_usage':True}))[1].decode('utf-8')
        events=[line[6:] for line in raw.splitlines() if line.startswith('data: ')]
        require(events and events[-1]=='[DONE]','SSE did not terminate correctly')
        chunks=[json.loads(x) for x in events[:-1]]; require(all('error' not in x for x in chunks),'SSE error')
        text=''.join(x['choices'][0]['delta'].get('content','') for x in chunks if x.get('choices'))
        require(text==plain['choices'][0]['message']['content'] and chunks[-1]['usage']==plain['usage'],'HTTP JSON/SSE output mismatch')
        require(any(x.get('choices') and x['choices'][0].get('finish_reason')==plain['choices'][0]['finish_reason'] for x in chunks),'SSE finish mismatch')
        # Disconnect a real SSE socket and confirm the pool can accept a subsequent request.
        req=urllib.request.Request(url+'/v1/chat/completions',data=json.dumps(dict(payload,stream=True,max_tokens=64)).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer '+key})
        with opener.open(req,timeout=150) as response: response.readline()
        end=time.monotonic()+150
        while time.monotonic()<end:
            state=obj('/readyz')
            if not state['busy'] and not state['waiting']: break
            time.sleep(.25)
        else: raise RuntimeError('Pool did not recover after socket close')
        retry=obj('/v1/chat/completions',payload); require(retry['choices'][0]['message']['content']==text,'Post-disconnect request mismatch')
        return {'workers':workers,'ready':ready,'auth_401':True,'static_assets_200':True,'json_sse_equal':True,'disconnect_then_retry':True,'note':'Actual HTTP socket; pool recovery checked, not proof that GPU kernel was preempted or generation was still active when disconnected. Not a browser DOM test.','response':plain,'sse_usage':chunks[-1]['usage']}
    def stop_server(self):
        if self.server is None:return
        p=self.server
        if p.poll() is None:
            p.terminate()
            try: p.wait(timeout=45)
            except subprocess.TimeoutExpired:
                p.kill();p.wait();self.failures.append('F_server_forced_stop');self.log('Server needed forced stop; inspect logs')
        self.server=None
    def phase_f(self,R):
        self.f_status='F_STARTED_INCOMPLETE'
        f=self.out/'Phase_F'; f.mkdir(); key=secrets.token_urlsafe(32); all_success=True
        for n in (1,2):
            gpu='0' if n==1 else '0,1'; devices='cuda:0' if n==1 else 'cuda:0,cuda:1'; idle()
            smoke=f/f'smoke_{n}gpu'; self.must(f'F_smoke_{n}gpu',[SERVE,'-m',F+'workflow01_verify_serving','--registry',R,'--devices',devices,'--output-root',smoke],gpu=gpu)
            reports=list(smoke.glob('*/report.json')); require(len(reports)==1 and load(reports[0])['status']=='F_FORMAL_INTERFACE_SMOKE_PASS_FULL_ACCEPTANCE_PENDING','Formal smoke did not pass')
            idle()
            with socket.socket() as s: s.bind(('127.0.0.1',0));port=s.getsockname()[1]
            env=dict(self.env,CUDA_VISIBLE_DEVICES=gpu,LLM_SERVING_API_KEY=key)
            self.log(f'===== F HTTP {n} GPU, loopback port {port} =====')
            with (self.logs/f'F_server_{n}gpu.log').open('x') as log:
                self.server=subprocess.Popen([str(SERVE),'-m',F+'workflow02_launch_server','--registry',str(R),'--devices',devices,'--host','127.0.0.1','--port',str(port)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                try:
                    opener=urllib.request.build_opener(urllib.request.ProxyHandler({})); deadline=time.monotonic()+300
                    while time.monotonic()<deadline:
                        require(self.server.poll() is None,'Serving process exited before ready')
                        try:
                            with opener.open(f'http://127.0.0.1:{port}/readyz',timeout=2) as rr: state=json.load(rr)
                            if state.get('ready') and state.get('workers')==n: break
                        except (OSError,ValueError): pass
                        time.sleep(1)
                    else: raise RuntimeError('Serving readiness timeout')
                    write(f/f'wire_{n}gpu.json',self.wire(port,n,key))
                    benchmark=f/f'http_{n}gpu.json'
                    self.must(f'F_http_{n}gpu',[SERVE,'-m',F+'workflow03_benchmark_serving','--url',f'http://127.0.0.1:{port}','--workers',str(n),'--model-id',MODEL,'--concurrency','1','2','4','--requests','16','--max-tokens','64','--output',benchmark],gpu=gpu,env={'LLM_SERVING_API_KEY':key})
                    b=load(benchmark); require(b['workers']==n and b['status']=='MEASURED_NOT_QUALITY_GATE' and len(b['levels'])==3 and [x['concurrency'] for x in b['levels']]==[1,2,4] and all(x['requests']==16 for x in b['levels']),'Unexpected benchmark workload')
                    all_success=all_success and all(x['success']==x['requests'] for x in b['levels'])
                finally: self.stop_server()
            idle()
        self.f_status='F_GPU_SMOKE_AND_HTTP_MEASURED_ALL_REQUESTS_SUCCESS' if all_success else 'F_GPU_SMOKE_AND_HTTP_MEASURED_REQUEST_FAILURES'
    def finish(self,error):
        try: self.stop_server()
        except Exception as exc:
            self.failures.append('F_server_cleanup_failure'); error=(error or '')+'; cleanup: '+str(exc)
        status=('EXP001_E_F_TECHNICAL_COMPLETE' if not error and not self.failures and self.e_status=='E_AUTOMATED_EVALUATION_COMPLETE' and self.f_status.endswith('ALL_REQUESTS_SUCCESS') else 'EXP001_FINAL_ACCEPTANCE_INCOMPLETE_OR_FAILURE')
        write(self.out/'summary.json',{'status':status,'completed_at':utc(),'release_commit':COMMIT,'historical_source_status':'UNRECOVERED','original_C09_quality_policy':'automatic_only_no_threshold','phase_e_status':self.e_status,'phase_e_missing':self.missing,'phase_f_status':self.f_status,'failed_required_stages':self.failures,'stages':self.steps,'reused_conditions':self.reused,'error':error,'remaining_scope':['E07 needs another formal experiment','Production/long-duration stability and real-model browser DOM acceptance not covered','No claim of capability threshold, semantic accuracy, kernel simultaneity, or production SLA'],'no_training':True,'temporary_server_process_stopped':self.server is None})
        files=sorted(p for p in self.out.rglob('*') if p.is_file())
        (self.out/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(self.out)}\n' for p in files))
        archive=self.out.with_suffix('.tar.gz')
        with tarfile.open(archive,'x:gz') as t: t.add(self.out,arcname=self.out.name)
        with tarfile.open(archive,'r:gz') as t:
            for m in t:
                if m.isfile():
                    p=self.out.parent/m.name
                    require(hashlib.sha256(t.extractfile(m).read()).hexdigest()==sha(p),'Archive readback mismatch')
        sidecar=archive.with_name(self.out.name+'.sha256'); sidecar.write_text(f'{sha(archive)}  {archive.name}\n')
        self.log('\n===== FINAL STATUS =====\n'+status+'\nPhase E: '+self.e_status+'\nPhase F: '+self.f_status+'\nMissing: '+str(self.missing)+'\nEvidence directory: '+str(self.out)+'\nArchive: '+str(archive)+'\nSHA256 file: '+str(sidecar))
        self.log('EVIDENCE_ARCHIVE_READBACK_PASS')
        return 0 if status=='EXP001_E_F_TECHNICAL_COMPLETE' else 1


def main():
    global ROOT, RELEASE, ZIP, COMMIT, RELEASE_SHA, PROFILE
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--authorize-e-f',action='store_true');p.add_argument('--idle-confirmed',action='store_true')
    p.add_argument('--release-dir',required=True,type=Path);p.add_argument('--release-zip',required=True,type=Path)
    p.add_argument('--release-commit',required=True);p.add_argument('--release-sha256',required=True)
    p.add_argument('--resume-from',type=Path,help='Verified prior v3 evidence directory, same release/runtime only')
    a=p.parse_args()
    if not (a.authorize_e_f and a.idle_confirmed):p.error('Explicit E/F authorization and exclusive GPU/backup idle confirmation required.')
    if not re.fullmatch('[0-9a-f]{40}',a.release_commit) or not re.fullmatch('[0-9a-f]{64}',a.release_sha256):p.error('Exact release commit and SHA256 required')
    RELEASE=a.release_dir.resolve();ZIP=a.release_zip.resolve();COMMIT=a.release_commit;RELEASE_SHA=a.release_sha256
    ROOT=RELEASE/'LLM_From_Scratch_to_Chat'; PROFILE=ROOT/'Experiment_Settings/evaluation_protocols/exp001/evaluation.json'
    require(Path(__file__).resolve().is_relative_to(ROOT),'Launch orchestrator from the new deployed release')
    os.environ['PATH']=str(Path.home()/'.local/bin')+':'+os.environ.get('PATH','')
    os.chdir(ROOT); sys.path.insert(0,str(ROOT)); runner=Runner(a); error=None
    runner.log('Evidence directory: '+str(runner.out))
    try:
        runner.preflight(); R=runner.phase_e(); runner.phase_f(R)
    except BaseException as exc:
        error=type(exc).__name__+': '+str(exc);traceback.print_exc();runner.log('STOP: '+error)
    return runner.finish(error)

if __name__=='__main__':raise SystemExit(main())
