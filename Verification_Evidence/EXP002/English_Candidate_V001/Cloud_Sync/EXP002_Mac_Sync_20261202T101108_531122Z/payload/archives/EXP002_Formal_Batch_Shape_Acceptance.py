#!/usr/bin/env python3
"""EXP002 isolated real-batch pilot, never starts a formal-scope task."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
from datetime import datetime, timezone

DATA = Path('/root/rivermind-data')
SHARED = Path('/root/rivermind-fs')
ROOT = DATA / 'post_training/EXP002_english_nanochat_candidate_v001'
ACCEPT = ROOT / 'source_reacceptance_runs/20261202T030844_912453Z'
SOURCE = ACCEPT / 'source'
ARCHIVE = ACCEPT.with_suffix('.tar.gz')
ARCHIVE_SHA = '7a57d85fa916dfeae5d162272620905c0381765abacaac57ba88910d419918b4'
SNAPSHOT = ROOT / 'published_sources/LLM_From_Scratch_to_Chat_20261202_110353.zip'
SNAPSHOT_SHA = 'c423597f250cda6edd5c8315f0284538609c680e52a45e4a4e5f87eed7735cc8'
COMMIT = '53421f6b112d3216d3ff777d93473e295fdeeef0'
PY = DATA / 'venvs/llm_from_scratch_to_chat/bin/python'
BASE = DATA / 'experiments/exp002_nanochat_185m/EXP002_formal_001/checkpoints/checkpoint_step_7080.pt'
BASE_SHA = '38ff6101448e614ddf91a85aa04469c7b0eb5534b85c59315301471d9304cf2b'
TOK = BASE.parents[1] / 'tokenizer.json'
TOK_SHA = '5090cdd4326839d478ad854c0d0eab802cc05a13d7ba03ac3bda1717f2edeb2f'
READY = ROOT / 'runs/20261202T013714_151287Z'
DATASETS = {'mid_training': (READY/'mid_packed_candidate','1d07085f12dbe8f6d2dd1ceb079d408c17f527894e6c8899570158ad0ca2da6b'), 'sft':(READY/'sft_assistant_candidate','4198c3c09269641e94107c40f741a904037fd3e2262cb4a23cc53499c9a9ecb2')}


def need(condition, msg):
    if not condition:
        raise RuntimeError(msg)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def pin(path, expected):
    need(path.is_file() and sha(path)==expected, f'identity mismatch: {path}')


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')


def gpu_idle():
    rows = subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.total,memory.used','--format=csv,noheader,nounits'],text=True)
    parsed = list(csv.reader(rows.splitlines(), skipinitialspace=True))
    need(len(parsed)==2 and all('RTX 4090' in row[1] for row in parsed),'expected two RTX 4090 devices')
    pids = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
    need(not pids, 'GPU compute processes present: '+pids)
    return [{'index':int(r[0]),'name':r[1],'total_mib':int(r[2]),'used_mib':int(r[3])} for r in parsed]


def run(cmd, log, env):
    print('COMMAND', *map(str,cmd),flush=True)
    with log.open('x',encoding='utf-8') as f:
        with subprocess.Popen(list(map(str,cmd)), cwd=SOURCE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as p:
            for line in p.stdout:
                f.write(line); f.flush(); print(line,end='',flush=True)
            need(p.wait()==0, f'command failed: {log}')


def inspect_metrics(path, stage, gpu_mib):
    with path.open(newline='',encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    train=[r for r in rows if r['event']=='train']; ev=[r for r in rows if r['event']=='eval']
    need([int(r['step']) for r in train]==[1,2,3,4],f'missing train steps: {path}')
    need([int(r['step']) for r in ev]==[2,4],f'missing eval steps: {path}')
    positions=524288 if stage=='mid_training' else 65536
    for r in train:
        need(int(r['tokens_seen'])==int(r['step'])*positions,'nominal position mismatch')
        need(0<int(r['supervised_tokens'])<=positions,'supervised token count invalid')
        for k in ['train_loss','grad_norm','adamw_lr','tokens_per_s','supervised_tokens_per_s','step_time_s']:
            v=float(r[k]); need(math.isfinite(v) and v>=0,f'nonfinite or negative {k}')
        need(float(r['tokens_per_s'])>0 and float(r['step_time_s'])>0 and float(r['supervised_tokens_per_s'])>0,'throughput invalid')
    for r in ev:
        need(all(math.isfinite(float(r[k])) and float(r[k])>0 for k in ('val_loss','perplexity')),'validation invalid')
    memory=[r for r in rows if r.get('peak_reserved_bytes')]
    need(memory and all(int(r['peak_reserved_bytes'])>=int(r['peak_allocated_bytes'])>0 for r in memory),'missing peak memory')
    reserved=max(int(r['peak_reserved_bytes']) for r in memory)
    return {'train':train,'eval':ev,'peak_allocated_bytes':max(int(r['peak_allocated_bytes']) for r in memory),'peak_reserved_bytes':reserved,'reserved_fraction_of_smallest_gpu':reserved/(gpu_mib*1024**2),'mean_nominal_positions_per_s':sum(float(r['tokens_per_s']) for r in train)/4,'mean_supervised_tokens_per_s':sum(float(r['supervised_tokens_per_s']) for r in train)/4}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--idle-confirmed',action='store_true',required=True)
    args=parser.parse_args()
    need(os.path.ismount(DATA) and os.path.ismount(SHARED),'storage mount missing')
    need(shutil.disk_usage(DATA).free>=40*1024**3,'need 40 GiB free for isolated pilots')
    need(PY.is_file() and SOURCE.is_dir(),'accepted runtime/source missing')
    gpu=gpu_idle(); print('GPU_IDLE_PASS',gpu,flush=True)
    pin(ARCHIVE,ARCHIVE_SHA); pin(SNAPSHOT,SNAPSHOT_SHA); pin(BASE,BASE_SHA); pin(TOK,TOK_SHA)
    for path,h in DATASETS.values(): pin(path/'manifest.json',h)
    with tarfile.open(ARCHIVE,'r:gz') as tar:
        def read_json(name):
            with tar.extractfile(name) as f: return json.load(f)
        binding=read_json('source_binding.json')
        receipt=read_json('adapter_receipt.json')
        candidates={stage:read_json(f'configs/{stage}_formal_candidate.json') for stage in DATASETS}
    need(binding['published_snapshot_sha256']==SNAPSHOT_SHA and binding['published_commit']==COMMIT,'source binding mismatch')
    need(receipt['status']=='EXP002_GENERIC_POSTTRAINING_SOURCE_REACCEPTANCE_PASS_FORMAL_REVIEW_PENDING' and receipt['formal_training_authorized'] is False,'unexpected receipt')
    for rel,h in binding['original_files'].items():
        path=SOURCE/rel
        need(path.resolve().is_relative_to(SOURCE.resolve()),'unsafe source path')
        pin(path,h)
    print('SOURCE_BINDING_PASS',len(binding['original_files']),flush=True)
    env=os.environ.copy()
    for k in ('PET_LOCAL_ADDR','GLOO_SOCKET_IFNAME','RANK','LOCAL_RANK','WORLD_SIZE','MASTER_ADDR','MASTER_PORT','PYTHONPATH','PYTHONHOME','CUDA_VISIBLE_DEVICES'):
        env.pop(k,None)
    env.update(HF_ENDPOINT='https://hf-mirror.com',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_XET='1',HF_HUB_DISABLE_TELEMETRY='1',PYTHONNOUSERSITE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='0,1')
    runroot=ROOT/'formal_batch_shape_runs'; runroot.mkdir(exist_ok=True)
    run_dir=Path(tempfile.mkdtemp(prefix=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_'),dir=runroot))
    evdir=run_dir/'evidence'; evdir.mkdir()
    print('RUN_DIR='+str(run_dir),flush=True)
    dump(evdir/'preflight.json',{'source_commit':COMMIT,'source_archive_sha256':SNAPSHOT_SHA,'prior_acceptance_sha256':ARCHIVE_SHA,'gpu':gpu,'script_sha256':sha(Path(__file__)),'formal_training_authorized':False})
    shutil.copyfile(Path(__file__),evdir/'implementation.py')
    parent, parent_sha, parent_steps, parent_stage=BASE,BASE_SHA,7080,'base'
    summary={}
    for stage in ('mid_training','sft'):
        dataset,ds_sha=DATASETS[stage]
        cfg=candidates[stage]
        expected=(4,32,685,34,3e-5) if stage=='mid_training' else (4,4,640,32,1e-5)
        need(tuple(cfg[k] for k in ('micro_batch_size','gradient_accumulation_steps','max_steps','warmup_steps','learning_rate'))==expected,'formal candidate changed')
        need(cfg['device']=='cuda' and cfg['precision']=='bf16' and cfg['tokenizer_path']==str(TOK),'candidate runtime mismatch')
        dump(evdir/f'{stage}_formal_candidate.json',cfg)
        checkpoints={}; metrics={}
        for mode in ('continuous','resumed'):
            ckdir=run_dir/stage/mode/'checkpoints'
            # Deliberately short PILOT schedule; retain actual batch shape and evaluation workload.
            pilot=dict(cfg,max_steps=4,warmup_steps=1,eval_interval=2,checkpoint_interval=2,keep_last_n_checkpoints=2,log_interval=1,checkpoint_dir=str(ckdir))
            config=evdir/f'{stage}_{mode}.json'; dump(config,pilot)
            cmd=[PY,'-B','-u','-m','torch.distributed.run','--standalone','--nproc-per-node=2','-m','Step06_post_training.post08_post_training','--stage',stage,'--scope','pilot','--parent-stage',parent_stage,'--parent-checkpoint',parent,'--parent-sha256',parent_sha,'--parent-steps',str(parent_steps),'--dataset',dataset,'--dataset-sha256',ds_sha,'--config',config,'--num-workers','0']
            if parent_stage=='mid_training':
                cmd+=['--parent-dataset-sha256',DATASETS['mid_training'][1],'--parent-base-sha256',BASE_SHA]
            if mode=='continuous': run(cmd,evdir/f'{stage}_continuous.log',env)
            else:
                run(cmd+['--stop-after-step','2'],evdir/f'{stage}_pause.log',env)
                need((ckdir/'checkpoint_step_2.pt').is_file(),'pause checkpoint missing')
                run(cmd+['--resume',ckdir/'checkpoint_step_2.pt'],evdir/f'{stage}_resume.log',env)
            final=ckdir/'checkpoint_step_4.pt'
            need(final.is_file(),'final pilot checkpoint missing')
            checkpoints[mode]={'path':str(final),'sha256':sha(final),'bytes':final.stat().st_size}
            csvpath=ckdir/'training_metrics.csv'
            metrics[mode]=inspect_metrics(csvpath,stage,min(g['total_mib'] for g in gpu))
            shutil.copyfile(csvpath,evdir/f'{stage}_{mode}_metrics.csv')
        run([PY,'-B','-u','-m','Workflows.Phase_C_SFT.workflow01_verify_before_c08','--_worker','compare',checkpoints['continuous']['path'],checkpoints['resumed']['path'],'4','1e-4','1e-5'],evdir/f'{stage}_compare.log',env)
        summary[stage]={'scope':'pilot','steps':4,'optimizer_updates_including_resume':8,'parent':str(parent),'parent_sha256':parent_sha,'dataset_sha256':ds_sha,'checkpoints':checkpoints,'metrics':metrics,'strict_resume':'PASS','reserved_over_90_percent':any(m['reserved_fraction_of_smallest_gpu']>0.9 for m in metrics.values())}
        dump(evdir/f'{stage}_summary.json',summary[stage])
        print('STAGE_SHAPE_PASS',stage,flush=True)
        parent=Path(checkpoints['continuous']['path']); parent_sha=checkpoints['continuous']['sha256']; parent_steps=4; parent_stage='mid_training'
    # Source and immutable inputs must remain unchanged.
    pin(BASE,BASE_SHA); pin(TOK,TOK_SHA); pin(SNAPSHOT,SNAPSHOT_SHA); pin(ARCHIVE,ARCHIVE_SHA)
    for path,h in DATASETS.values(): pin(path/'manifest.json',h)
    for rel,h in binding['original_files'].items(): pin(SOURCE/rel,h)
    need(not any(p.name.endswith('.pt') for p in evdir.iterdir()),'unexpected weight file in evidence')
    status='FORMAL_BATCH_SHAPE_TECHNICAL_PASS_REVIEW_PENDING'
    dump(evdir/'receipt.json',{'status':status,'formal_training_authorized':False,'formal_training_started':False,'source_commit':COMMIT,'pilot_schedule_changed':True,'strict_resume_rtol':1e-4,'strict_resume_atol':1e-5,'memory_review_required':any(x['reserved_over_90_percent'] for x in summary.values()),'stages':summary})
    files=sorted(p for p in evdir.iterdir() if p.is_file())
    (evdir/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in files),encoding='utf-8')
    archive=run_dir.with_suffix('.tar.gz')
    with tarfile.open(archive,'x:gz') as tar:
        for p in sorted(evdir.iterdir()): tar.add(p,arcname=p.name)
    dest=SHARED/('EXP002_formal_batch_shape_'+run_dir.name); dest.mkdir()
    output=dest/archive.name; shutil.copyfile(archive,output); pin(output,sha(archive))
    (dest/(archive.name+'.sha256')).write_text(f'{sha(archive)}  {archive.name}\n',encoding='utf-8')
    print(status,flush=True); print('RECEIPT_EXPORT='+str(dest)); print('EVIDENCE_ARCHIVE='+str(archive)); print('EVIDENCE_SHA256='+sha(archive)); print('FORMAL_TRAINING_AUTHORIZED=false')

if __name__=='__main__':
    main()
