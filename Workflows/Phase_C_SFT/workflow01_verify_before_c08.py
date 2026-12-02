#!/usr/bin/env python3
"""Phase C pre-C08 acceptance workflow. Run from project root with python -m Workflows.Phase_C_SFT.workflow01_verify_before_c08. Python 3.12+; uv required."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
import traceback
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
MODULE = "Workflows.Phase_C_SFT.workflow01_verify_before_c08"
SCRIPT = Path(__file__).resolve()
UV = ['uv', 'run', '--no-sync']


def write(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def tree_compare(a, b, rtol, atol, key='root'):
    import torch
    if isinstance(a, torch.Tensor):
        require(isinstance(b, torch.Tensor), f'{key}: type')
        torch.testing.assert_close(a, b, rtol=rtol if a.is_floating_point() else 0,
                                   atol=atol if a.is_floating_point() else 0, msg=lambda m: f'{key}: {m}')
    elif isinstance(a, dict):
        require(isinstance(b, dict) and a.keys() == b.keys(), f'{key}: keys')
        for k in a:
            tree_compare(a[k], b[k], rtol, atol, f'{key}.{k}')
    elif isinstance(a, (list, tuple)):
        require(type(a) is type(b) and len(a) == len(b), f'{key}: sequence')
        for i, (x, y) in enumerate(zip(a, b)):
            tree_compare(x, y, rtol, atol, f'{key}[{i}]')
    elif isinstance(a, float):
        require(math.isclose(a, b, rel_tol=rtol, abs_tol=atol), f'{key}: {a} != {b}')
    else:
        require(a == b, f'{key}: mismatch')


def compare_checkpoints(left, right, step, rtol, atol):
    import torch
    a = torch.load(left, map_location='cpu', weights_only=True)
    b = torch.load(right, map_location='cpu', weights_only=True)
    require(a['global_step'] == b['global_step'] == step, 'wrong final step')
    for k in ('model', 'optimizers'):
        tree_compare(a[k], b[k], rtol, atol, k)
    for k in ('task_identity', 'model_config', 'dataset_sha256', 'tokenizer_sha256', 'format', 'world_size'):
        tree_compare(a.get(k), b.get(k), 0, 0, k)
    tree_compare(a['rank_rng_states'], b['rank_rng_states'], 0, 0, 'rank_rng_states')
    cfg1, cfg2 = dict(a['training_config']), dict(b['training_config'])
    cfg1.pop('checkpoint_dir'); cfg2.pop('checkpoint_dir')
    tree_compare(cfg1, cfg2, 0, 0, 'training_config')
    del a, b
    def metrics(path):
        with (Path(path).parent / 'training_metrics.csv').open(newline='', encoding='utf-8') as f:
            result = {}
            for row in csv.DictReader(f):
                if row['event'] not in ('train', 'eval'):
                    continue
                key = (row['event'], int(row['step']))
                require(key not in result, f'duplicate metrics row: {key}')
                result[key] = {k: float(row[k]) for k in ('train_loss', 'grad_norm', 'adamw_lr', 'supervised_tokens', 'tokens_seen', 'val_loss', 'perplexity') if row.get(k)}
            return result
    ma, mb = metrics(left), metrics(right)
    require(all(('train', i) in ma for i in range(1, step+1)) and ('eval',step) in ma, 'missing train/final eval metrics')
    tree_compare(ma, mb, rtol, atol, 'metrics')
    print(f'CHECKPOINT_AND_METRICS_PASS: {left} vs {right}; rtol={rtol}, atol={atol}')


def tiny(out):
    import torch
    from dataclasses import replace
    from Step01_tokenizer.tokenizer01_bpe_core import SPECIAL_TOKENS
    from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
    from Step03_model.model00_configure.model00_config import BaseModelConfig
    from Step03_model.model03_GPT_model.gpt_model import GPT
    from Step04_training_pipeline.pipeline01_configure import TrainingConfig
    from Step04_training_pipeline.pipeline03_optimizer import build_optimizers
    from Step04_training_pipeline.pipeline05_checkpoint import save_checkpoint
    from Step04_training_pipeline.pipeline06_evaluator import evaluate
    from Step02_data.data06_data_loader import build_dataloader
    from Step06_post_training.post02_chat_template import render_conversation
    from Step06_post_training.post03_sft_data import prepare_sft_data, verify_sft_data
    from Step06_post_training.post04_sft_dataset import SFTDataset
    from Step06_post_training.post06_sft_train import run_post_training
    from Step05_inference_pipeline.inference00_config import InferenceConfig
    from Step07_chat.chat01_engine import ChatEngine
    torch.set_num_threads(1)
    torch.manual_seed(42)
    vocab = {i: bytes([i]) for i in range(256)}
    special = {s: 256+i for i, s in enumerate(SPECIAL_TOKENS)}
    vocab.update({i: s.encode() for s, i in special.items()})
    tokenpath = out/'tokenizer.json'
    ByteLevelBPETokenizer(vocab, special).save(tokenpath)
    tok = ByteLevelBPETokenizer.load(tokenpath)
    def msg(q, a): return [{'role':'user','content':q}, {'role':'assistant','content':a}]
    train = [msg('A','X'), msg('B','Y')]
    val = [msg('C','X')]
    for name, rows in [('train',train), ('val',val)]:
        (out/f'{name}.jsonl').write_text(''.join(json.dumps({'messages':m})+'\n' for m in rows), encoding='utf-8')
    context = 32
    manifest = prepare_sft_data(out/'train.jsonl', out/'val.jsonl', out/'data', tok, context)
    verify_sft_data(out/'data', tok.fingerprint, context)
    dataset = SFTDataset(out/'data'/'train', context, tok.encode_special('<|bos|>'))
    for i, m in enumerate(train):
        ids, mask = render_conversation(tok, m)
        x,y = dataset[i]
        require(x[:len(ids)-1].tolist() == ids[:-1], 'input alignment')
        expected = [t if flag else -100 for t,flag in zip(ids[1:],mask[1:])]
        require(y[:len(expected)].tolist() == expected and bool((y[len(expected):]==-100).all()), 'label alignment')
    model = GPT(BaseModelConfig(vocab_size=len(tok.vocab), context_length=context,d_model=32,n_layers=1,n_heads=4,n_kv_heads=2,d_ff=64))
    cfg = TrainingConfig(device='cpu',precision='fp32',seed=42,deterministic=True,micro_batch_size=2,gradient_accumulation_steps=1,max_steps=120,warmup_steps=0,learning_rate=.005,weight_decay=0.,min_lr_ratio=.5,eval_interval=120,eval_batches=1,checkpoint_interval=120,log_interval=10,tokenizer_path=str(tokenpath),checkpoint_dir=str(out/'overfit'),log_csv=True)
    base = out/'base.pt'
    base_cfg = replace(cfg, max_steps=1)
    save_checkpoint(base, model, build_optimizers(model,base_cfg,adamw_only=True),1,base_cfg,'synthetic-only',tok.fingerprint)
    loader = build_dataloader(dataset,2)
    before = evaluate(model,loader,'cpu')['val_loss']
    require(run_post_training(base, out/'data', cfg, stage='sft', parent_stage='base', scope='pilot',
                              parent_sha256=sha(base), parent_steps=1,
                              dataset_sha256=sha(out/'data'/'manifest.json')) == 120, 'tiny steps')
    ck = out/'overfit'/'checkpoint_step_120.pt'
    engine = ChatEngine(InferenceConfig(checkpoint_path=str(ck),tokenizer_path=str(tokenpath),device='cpu',greedy=True,max_new_tokens=4))
    after = evaluate(engine.model,loader,'cpu')['val_loss']
    outputs = []
    for m in train:
        answer = engine.chat(m[:-1]); stream = ''.join(engine.stream(m[:-1]))
        require(answer == stream == m[-1]['content'], f'tiny overfit generation: {answer!r}')
        outputs.append({'messages':m,'generated':answer})
    require(after < .3 and after < before*.2, f'overfit loss: {before} -> {after}')
    # C01 tests cover strict resume; this workflow checks learned behavior end to end.
    write(out/'tiny_result.json',{'train_loss_before':before,'train_loss_after':after,'generations':outputs,'manifest':manifest,'scope':'synthetic memorization only'})
    print(f'TINY_OVERFIT_PASS: {before:.6f} -> {after:.6f}')


def inspect_real(args):
    import torch
    from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
    from Step03_model.model00_configure.model00_config import BaseModelConfig
    from Step04_training_pipeline.pipeline05_checkpoint import read_parent_checkpoint
    from Step06_post_training.post02_chat_template import render_conversation
    from Step06_post_training.post03_sft_data import prepare_sft_data, verify_sft_data
    out, base, tokenizer, train, val, n, expected, precision = args
    out=Path(out); n=int(n); expected=int(expected)
    require(sys.platform=='linux','C07 requires Linux target')
    require(torch.cuda.device_count() >= n and torch.distributed.is_nccl_available(), 'target CUDA/NCCL unavailable')
    devices=[]
    for i in range(n):
        with torch.cuda.device(i):
            if precision=='bf16': require(torch.cuda.is_bf16_supported(including_emulation=False),f'GPU {i} lacks native BF16')
            p=torch.cuda.get_device_properties(i)
            devices.append({'index':i,'name':p.name,'memory_bytes':p.total_memory,'capability':list(torch.cuda.get_device_capability(i))})
    tok=ByteLevelBPETokenizer.load(tokenizer); ck, digest=read_parent_checkpoint(base,tok.fingerprint,parent_stage='base',scope='formal',expected_steps=expected)
    cfg=BaseModelConfig(**ck['model_config'])
    require(ck['global_step']==expected, f'Base step {ck["global_step"]} != {expected}')
    require(cfg.vocab_size==len(tok.vocab),'Base vocabulary mismatch')
    require((cfg.n_layers,cfg.d_model,cfg.n_heads,cfg.n_kv_heads,cfg.d_ff,cfg.vocab_size,cfg.context_length)==(16,768,8,2,2048,6400,512),'Not the current EXP001 architecture')
    del ck
    manifest=prepare_sft_data(train,val,out/'data',tok,cfg.context_length)
    ds=verify_sft_data(out/'data',tok.fingerprint,cfg.context_length)
    # Pilot inputs should fit context; any filtering requires review, not silent pass.
    require(all(s['too_long']==0 and s['duplicates']==0 for s in manifest['splits'].values()),'pilot data has duplicates/overlong records; review manifest')
    prompts=[]
    with open(val,encoding='utf-8') as f:
        for line in f:
            if not line.strip(): continue
            m=json.loads(line)['messages'][:-1]
            ids,_=render_conversation(tok,m,for_generation=True)
            if len(ids)+16<=cfg.context_length: prompts.append({'messages':m})
            if len(prompts)==3: break
    require(prompts,'no val prompt fits generation budget')
    (out/'prompts.jsonl').write_text(''.join(json.dumps(m,ensure_ascii=False)+'\n' for m in prompts),encoding='utf-8')
    write(out/'assets.json',{'base_sha256':digest,'base_step':expected,'tokenizer_sha256':tok.fingerprint,'dataset_sha256':ds,'model_config':vars(cfg),'torch':str(torch.__version__),'cuda':torch.version.cuda,'devices':devices,'manifest':manifest})
    print('REAL_ASSETS_PASS', digest, ds)


def verify_real(args):
    import torch
    from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
    from Step06_post_training.post03_sft_data import verify_sft_data
    from Step05_inference_pipeline.inference00_config import InferenceConfig
    from Step07_chat.chat01_engine import ChatEngine
    out,base,tokenizer,ck,step=args; out=Path(out)
    asset=json.loads((out/'assets.json').read_text())
    tok=ByteLevelBPETokenizer.load(tokenizer)
    require(sha(base)==asset['base_sha256'] and tok.fingerprint==asset['tokenizer_sha256'],'parent assets changed')
    require(verify_sft_data(out/'data',tok.fingerprint,512)==asset['dataset_sha256'],'data changed')
    payload=torch.load(ck,map_location='cpu',weights_only=True)
    require(payload['global_step']==int(step) and payload['task_identity']['parent_checkpoint_sha256']==asset['base_sha256'],'SFT identity mismatch')
    require(payload['dataset_sha256']==asset['dataset_sha256'] and payload['tokenizer_sha256']==asset['tokenizer_sha256'],'SFT dataset/tokenizer mismatch')
    del payload
    result=json.loads((out/'assistant_eval.json').read_text())
    require(math.isfinite(result['assistant_loss']) and math.isfinite(result['assistant_ppl']),'nonfinite evaluation')
    engine=ChatEngine(InferenceConfig(checkpoint_path=ck,tokenizer_path=tokenizer,device='cuda',greedy=True,max_new_tokens=16))
    for line in (out/'prompts.jsonl').read_text().splitlines():
        m=json.loads(line)['messages']; answer=engine.chat(m)
        require(answer==''.join(engine.stream(m)),'real chat streaming mismatch')
    print('REAL_EVAL_AND_CHAT_INTERFACE_PASS (quality requires human review)')


def worker(argv):
    op,*args=argv
    if op=='tiny': tiny(Path(args[0]))
    elif op=='inspect': inspect_real(args)
    elif op=='compare': compare_checkpoints(args[0],args[1],int(args[2]),float(args[3]),float(args[4]))
    elif op=='verify': verify_real(args)
    else: raise ValueError(op)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['local','full'],default='local')
    for name in ('base-checkpoint','tokenizer','train-jsonl','val-jsonl'):
        p.add_argument('--'+name,type=Path)
    p.add_argument('--synthetic-pilot',action='store_true',help='generate small synthetic smoke corpus; not formal SFT corpus')
    p.add_argument('--expected-base-step',type=int,default=10705)
    p.add_argument('--gpus',type=int,default=2)
    p.add_argument('--precision',choices=['fp32','bf16'],default='bf16')
    p.add_argument('--compile-model',action='store_true')
    p.add_argument('--micro-batch-size',type=int,default=1)
    p.add_argument('--accumulation',type=int,default=2)
    p.add_argument('--output-root',type=Path,default=Path('Verification_Evidence/C_PreC08'))
    a=p.parse_args()
    require(Path.cwd().resolve()==ROOT and (ROOT/'Step06_post_training').is_dir(),'run from the project root: python3 -m Workflows.Phase_C_SFT.workflow01_verify_before_c08')
    require(shutil.which('uv') is not None,'uv unavailable')
    require(a.gpus>=2 and a.micro_batch_size>=1 and a.accumulation>=1,'invalid GPU/batch configuration')
    require(not any(os.environ.get(k) for k in ('RANK','LOCAL_RANK','WORLD_SIZE')),'run outside torchrun')
    paths=[]
    if a.mode=='full':
        require(not a.synthetic_pilot or (a.train_jsonl is None and a.val_jsonl is None),'choose synthetic pilot OR supplied train/val files')
        inputs=(a.base_checkpoint,a.tokenizer) if a.synthetic_pilot else (a.base_checkpoint,a.tokenizer,a.train_jsonl,a.val_jsonl)
        for x in inputs:
            require(x is not None and x.is_file(),'full mode requires Base checkpoint, tokenizer and pilot data (or --synthetic-pilot)')
            paths.append(str(x.resolve()))
        require(len(set(paths))==len(paths),'inputs must be distinct')
    out=(a.output_root.resolve()/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    out.mkdir(parents=True,exist_ok=False)
    report={'mode':a.mode,'synthetic_pilot':a.synthetic_pilot,'status':'RUNNING','started_utc':datetime.now(timezone.utc).isoformat(),'inputs':paths,'stages':[], 'formal_training_authorized':False,'script_sha256':sha(SCRIPT),'requested_config':{'gpus':a.gpus,'precision':a.precision,'compile_model':a.compile_model,'micro_batch_size':a.micro_batch_size,'gradient_accumulation_steps':a.accumulation},'manual_gates':['B08 final artifact acceptance and independent backup','B09 Base quality approval','formal SFT corpus provenance/license/quality and splits audit','review pilot generation and GPU memory/throughput; formal target configuration and budget freeze','operator authorization for C08']}
    reportpath=out/'report.json'
    write(reportpath,report)
    env=dict(os.environ, PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8', NVIDIA_TF32_OVERRIDE='0')
    def run(name,cmd,check=None,overrides=None):
        stage={'name':name,'environment_overrides':overrides or {},'command':list(map(str,cmd)),'status':'RUNNING','log':name+'.log'}
        report['stages'].append(stage); write(reportpath,report)
        print('\n===',name, '===', flush=True); print(shlex.join(stage['command']),flush=True)
        start=time.monotonic()
        try:
            with (out/stage['log']).open('w',encoding='utf-8') as log:
                proc=subprocess.Popen(stage['command'],cwd=ROOT,env={**env, **(overrides or {})},stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',bufsize=1)
                try:
                    for line in proc.stdout: print(line,end='',flush=True); log.write(line); log.flush()
                    stage['returncode']=proc.wait()
                except BaseException:
                    proc.terminate(); proc.wait(); raise
            require(stage['returncode']==0,f'{name} exit {stage["returncode"]}')
            if check: check()
            stage['status']='PASS'
        except BaseException as e:
            stage['status']='FAIL'; stage['error']=str(e); raise
        finally:
            stage['seconds']=round(time.monotonic()-start,2); write(reportpath,report)
    def py(name,module,*args): run(name,UV+['python','-m',module]+list(map(str,args)))
    def internal(name,*args): run(name,UV+['python','-m',MODULE,'--_worker']+list(map(str,args)),overrides={'CUDA_VISIBLE_DEVICES':''} if args[0]=='tiny' else None)
    def tests(name,target,strict):
        xml=out/(name+'.xml')
        def check():
            cases=ET.parse(xml).findall('.//testcase'); require(cases,'no tests collected')
            skips=[]; unexpected=[]
            for case in cases:
                skipped=case.find('skipped')
                if skipped is None: continue
                reason=(skipped.get('message') or '')+' '+(skipped.text or '')
                item={'test':case.get('classname','')+'.'+case.get('name',''),'reason':reason}
                skips.append(item)
                # Only legacy platform skips permitted; Phase C must never skip.
                legacy=case.get('classname','')
                allowed=(not strict and (('test_phaseb04_mixed_precision' in legacy and any(t in reason for t in ('CUDA required','native CUDA BF16 required','CUDA compile requires working Triton'))) or ('test_phaseb13_final_training_readiness' in legacy and 'Symlink not supported' in reason)))
                if not allowed: unexpected.append(item)
            write(out/(name+'_skips.json'),skips)
            require(not unexpected,f'unexpected skipped tests: {unexpected}')
            if strict: require(len(cases)>=11,'expected at least 11 SFT tests')
        run(name,UV+['python','-m','pytest',target,'-v',f'--junitxml={xml}'],check,overrides={'CUDA_VISIBLE_DEVICES':''})
    try:
        run('C01_lock',['uv','lock','--check'])
        run('C01_sync',['uv','sync','--locked','--inexact','--extra','hf','--group','dev'])
        run('C01_dependencies',['uv','pip','check'])
        tests('C01_SFT_tests','Test/test_phase_C',True)
        tests('C01_full_regression','Test',False)
        t=out/'tiny'; t.mkdir()
        internal('C02_C05_tiny_end_to_end','tiny',t)
        if a.mode=='local':
            report['status']='LOCAL_PASS_C06_C07_PENDING'
        else:
            real=out/'real'; real.mkdir()
            if a.synthetic_pilot:
                for name, pairs in [('train',[('1+1等于几？','2。'),('用英文说你好。','Hello.'),('中国的首都是哪里？','北京。'),('把3和4相加。','7。')]),('val',[('2+2等于几？','4。'),('用英文说谢谢。','Thank you.')])]:
                    f=real/f'{name}_synthetic.jsonl'
                    f.write_text(''.join(json.dumps({'messages':[{'role':'user','content':q},{'role':'assistant','content':ans}]},ensure_ascii=False)+'\n' for q,ans in pairs),encoding='utf-8')
                    paths.append(str(f))
                write(reportpath,report)
            base,tokenizer,train,val=paths
            internal('C06_real_assets','inspect',real,*paths,a.gpus,a.expected_base_step,a.precision)
            # JSON is valid YAML; derive isolated short-run configs from explicit fixed fields.
            def config(name,steps,precision,compile_model=False):
                d=real/name; d.mkdir()
                cfg={'tokenizer_path':tokenizer,'checkpoint_dir':str(d/'checkpoints'),'device':'cuda','precision':precision,'deterministic':True,'compile_model':compile_model,'micro_batch_size':a.micro_batch_size,'gradient_accumulation_steps':a.accumulation,'max_steps':steps,'warmup_steps':0,'learning_rate':.0001,'weight_decay':.01,'betas':[.9,.95],'grad_clip':1.,'seed':42,'eval_interval':2,'eval_batches':2,'eval_batch_size':1,'checkpoint_interval':2,'keep_last_n_checkpoints':1,'log_interval':1,'log_csv':True}
                path=d/'pilot.yaml'; write(path,cfg); return path,d/'checkpoints'/f'checkpoint_step_{steps}.pt'
            # Four retained full checkpoints + temporary atomic save space; no deletion of input assets.
            # Estimate 104M FP32 params + two FP32 AdamW moments (12 bytes/param).
            require(shutil.disk_usage(real).free>=8*1024**3,'reserve at least 8 GiB free for short pilot checkpoints')
            module='Step06_post_training.post06_sft_train'
            pins=json.loads((real/'assets.json').read_bytes())
            def training(name,conf,gpus,*extra):
                launch=['python'] if gpus==1 else ['torchrun','--standalone',f'--nproc_per_node={gpus}']
                run(name, UV+launch+['-m', module, '--stage', 'sft', '--parent-stage', 'base',
                    '--scope', 'formal', '--parent-checkpoint', base, '--parent-sha256', pins['base_sha256'],
                    '--parent-steps', str(pins['base_step']), '--dataset', str(real/'data'),
                    '--dataset-sha256', pins['dataset_sha256'], '--config', str(conf)]+list(map(str,extra)))
            single,single_ck=config('single',2,'fp32'); training('C06_single_gpu_FP32',single,1)
            require(single_ck.is_file(),'single GPU final checkpoint absent')
            full,full_ck=config('continuous',4,a.precision,a.compile_model)
            rep,rep_ck=config('repeat',4,a.precision,a.compile_model)
            split,split_ck=config('resumed',4,a.precision,a.compile_model)
            training('C07_DDP_continuous',full,a.gpus)
            training('C07_DDP_repeat',rep,a.gpus)
            training('C07_DDP_pause',split,a.gpus,'--stop-after-step',2)
            training('C07_DDP_resume',split,a.gpus,'--resume',split_ck.parent/'checkpoint_step_2.pt')
            # Fixed tolerance consistent with previous B06.14 policy; not bitwise claim.
            internal('C07_repeat_compare','compare',full_ck,rep_ck,4,1e-4,1e-5)
            internal('C07_resume_compare','compare',full_ck,split_ck,4,1e-4,1e-5)
            py('C07_assistant_eval','Step06_post_training.post07_sft_evaluate','--checkpoint',full_ck,'--tokenizer',tokenizer,'--dataset',real/'data','--output',real/'assistant_eval.json','--device','cuda','--batch-size',1)
            py('C07_chat_eval','Step07_chat.chat03_evaluate','--checkpoint',full_ck,'--tokenizer',tokenizer,'--prompts',real/'prompts.jsonl','--output',real/'chat_generation.json','--device','cuda','--max-new-tokens',16)
            internal('C07_real_asset_recheck_and_stream','verify',real,base,tokenizer,full_ck,4)
            report['status']='C01_C07_PILOT_TECHNICAL_PASS_C08_REVIEW_PENDING'
        return 0
    except BaseException as exc:
        report['status']='FAILED'; report['error']=str(exc); traceback.print_exc(); return 1
    finally:
        report['finished_utc']=datetime.now(timezone.utc).isoformat(); write(reportpath,report)
        print(f'\n{report["status"]}\nEvidence: {reportpath}',flush=True)


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--_worker': worker(sys.argv[2:])
    else: sys.exit(main())
