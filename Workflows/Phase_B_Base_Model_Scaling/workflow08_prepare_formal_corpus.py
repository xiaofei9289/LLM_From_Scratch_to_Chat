"""B07 formal data orchestration: fixed sources, disjoint splits, BPE trials, existing dataset workflow."""
import argparse
import hashlib
import heapq
import json
import os
import subprocess
import sys
import time
import zipfile
from contextlib import ExitStack
from pathlib import Path
from tempfile import mkdtemp

import yaml
from Step00_corpus.corpus02_reader import iter_documents
from Step00_corpus.corpus01_sources import parse_hf_source
from .workflow05_prepare_experiment_data import file_identity, prepare_experiment_data
from Step00_corpus.corpus04_parallel_audit import ordered_map, cache_workspace, parallel_scan_shards, read_hashes

SPLITS = ('train', 'validation', 'calibration', 'test')
MODELS = {'EXP001': 'exp001_minimind_104m', 'EXP002': 'exp002_nanochat_185m', 'EXP003': 'exp003_nanochat_d20_561m'}
REPOS = {'mini': ('jingyaogong/minimind_dataset', 'f66c92ca277fe7a71a217a1d1e8d43a84684f934'),
         'fine': ('karpathy/fineweb-edu-100b-shuffle', '4c8f30d6756da75362432a4d5569e1b229263b71')}
EVAL = {'validation': 'shard_01822.parquet', 'calibration': 'shard_01820.parquet', 'test': 'shard_01821.parquet'}


def dump(path, data):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).digest()


def write_doc(f, text):
    f.write(json.dumps({'text': text}, ensure_ascii=False)+'\n')


def verify_raw(root, batch):
    # The existing downloader validates against the embedded remote manifest before publishing.
    m = root/'reports'/f'raw_corpus_{batch}_verified.json'
    records = read(m)['files']
    count = {'first': 4, 'exp003': 240}[batch]
    expected = {'pretrain_hq.jsonl', *EVAL.values(), *(f'shard_{i:05d}.parquet' for i in range(count))}
    paths = {}
    for r in records:
        repo, rev, name = parse_hf_source(r['source'])
        if (repo, rev) != REPOS['mini' if name == 'pretrain_hq.jsonl' else 'fine'] or name in paths:
            raise ValueError('Unexpected or duplicate source: '+r['source'])
        role = 'unsplit' if name == 'pretrain_hq.jsonl' else next((k for k,v in EVAL.items() if v == name), 'train')
        p = Path(r['path']).resolve()
        if name != p.name or r['candidate_role'] != role or file_identity(p) != {k:r[k] for k in ('path','bytes','sha256')}:
            raise ValueError('Invalid raw file identity: '+str(p))
        paths[name] = p
    if set(paths) != expected:
        raise ValueError('Incomplete or unexpected raw files')
    return paths, records


def mini_split(path, out):
    """Same seeded content-hash rule as first audit; train duplicates retained."""
    paths = {s:out/f'{s}.jsonl' for s in SPLITS}
    stats = {s:dict(documents=0, retained=0, duplicate_eval=0, characters=0) for s in SPLITS}
    seen = set()
    blank = 0
    with ExitStack() as stack:
        writers = {s:stack.enter_context(p.open('w', encoding='utf-8', newline='\n')) for s,p in paths.items()}
        for text in iter_documents(path):
            if not text.strip():
                blank += 1
                continue
            score = int.from_bytes(digest('42:'+text)[:4], 'big')/2**32
            s = 'train' if score < .99 else 'validation' if score < .995 else 'calibration' if score < .9975 else 'test'
            info = stats[s]
            info['documents'] += 1
            if s != 'train':
                key = digest(text)
                if key in seen:
                    info['duplicate_eval'] += 1
                    continue
                seen.add(key)
            write_doc(writers[s], text)
            info['retained'] += 1
            info['characters'] += len(text)
    if any(not v['retained'] for v in stats.values()):
        raise ValueError('Empty MiniMind split')
    dump(out/'split_report.json', dict(seed=42, ratios=[.99,.005,.0025,.0025], blank=blank, stats=stats,
        files={s:file_identity(p) for s,p in paths.items()}, scope='exact text; train duplicates retained; evaluation deduplicated'))
    return [paths['train']], {s:paths[s] for s in SPLITS[1:]}


def fine_split(paths, out, *, workers=1, cache_dir=None):
    """Clean a common held-out set against the union of all 240 train shards."""
    train = [paths[f'shard_{i:05d}.parquet'] for i in range(240)]
    eval_hashes = {digest(t) for name in EVAL.values() for t in iter_documents(paths[name]) if t.strip()}
    contamination = set()
    train_stats = []
    if workers > 1 or cache_dir is not None:
        # Cache raw hashes, not evaluation-specific matches: changed evaluation always recomputes intersection.
        with cache_workspace(cache_dir) as cache:
            for i, (p, part) in enumerate(zip(train, parallel_scan_shards(train, cache, workers=workers), strict=True)):
                stats = read(part/'stats.json')
                train_stats.append(dict(path=str(p), documents=stats['documents'], characters=stats['characters'],
                                        whitespace_only=stats['whitespace_only']))
                contamination.update(h for h in read_hashes(part) if h in eval_hashes)
                if i%10 == 9 or i==len(train)-1:
                    print(f'[SCAN] FineWeb train {i+1}/{len(train)}', flush=True)
    else:
        for i,p in enumerate(train):
            docs = chars = blanks = 0
            for t in iter_documents(p):
                docs += 1; chars += len(t); blanks += int(not t.strip())
                key = digest(t)
                if key in eval_hashes:
                    contamination.add(key)
            train_stats.append(dict(path=str(p), documents=docs, characters=chars, whitespace_only=blanks))
            if i%10 == 9 or i==239:
                print(f'[SCAN] FineWeb train {i+1}/240', flush=True)
    seen = set()
    heldout = {}
    stats = {}
    # Deterministic priority: validation, calibration, then test; never move text into train.
    for s,name in EVAL.items():
        p = out/f'{s}.jsonl'; heldout[s] = p
        info = dict(retained=0, blank=0, train_overlap_removed=0, eval_duplicate_removed=0)
        with p.open('w',encoding='utf-8',newline='\n') as f:
            for text in iter_documents(paths[name]):
                if not text.strip(): info['blank'] += 1; continue
                key = digest(text)
                if key in contamination: info['train_overlap_removed'] += 1; continue
                if key in seen: info['eval_duplicate_removed'] += 1; continue
                seen.add(key); write_doc(f,text); info['retained'] += 1
        if not info['retained']:
            raise ValueError('Empty held-out split: '+s)
        stats[s] = info
    dump(out/'split_report.json',dict(train=train_stats,eval_stats=stats,unique_train_eval_matches=len(contamination),
         files={s:file_identity(p) for s,p in heldout.items()},scope='exact text; shared across both English experiments; raw train preserved including whitespace; no near-duplicate audit'))
    return train, heldout


def ranked_sample(path, quota, cap):
    """Smallest deterministic hash-ranked document prefix covering quota, bounded by quota+cap."""
    heap=[]; total=0
    for i,text in enumerate(iter_documents(path)):
        if not text.strip(): continue
        clipped=text[:cap]
        rank=int.from_bytes(digest(f'42:{i}:'+text), 'big')
        if total >= quota and heap and rank >= -heap[0][0]:
            continue
        heapq.heappush(heap, (-rank,-i,clipped)); total+=len(clipped)
        while heap and total-len(heap[0][2])>=quota:
            total-=len(heapq.heappop(heap)[2])
    if total<quota:
        raise ValueError(f'Not enough characters in {path}: {total}/{quota}')
    return [t for _,_,t in sorted(heap,reverse=True)]


def _sample_task(args):
    return ranked_sample(*args)


def sample_files(train, out, budgets, cap, *, workers=1):
    """Sample all train shards with equal character quotas, not just the first shard."""
    outputs = {b:out/f'sample_{b}.jsonl' for b in budgets}
    with ExitStack() as stack:
        writers={b:stack.enter_context(p.open('w',encoding='utf-8',newline='\n')) for b,p in outputs.items()}
        maximum = max(budgets)
        tasks = [(p, maximum//len(train)+int(i<maximum%len(train)), cap) for i,p in enumerate(train)]
        for i,texts in enumerate(ordered_map(_sample_task, tasks, workers)):
            quota=lambda b: b//len(train)+int(i<b%len(train))
            for b in budgets:
                remaining=quota(b)
                for t in texts:
                    if remaining<=0: break
                    t=t[:remaining]; write_doc(writers[b],t); remaining-=len(t)
                if remaining: raise AssertionError('Sample quota not satisfied')
            if i%20==19 or i==len(train)-1: print(f'[SAMPLE] {i+1}/{len(train)} files',flush=True)
    return outputs


def train_worker(args):
    import resource  # formal BPE worker runs on Linux
    from Step01_tokenizer.tokenizer00_config import TokenizerConfig
    from Step01_tokenizer.tokenizer04_train_tokenizer import train_tokenizer
    from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
    start=time.monotonic()
    t=train_tokenizer(TokenizerConfig(vocab_size=args.vocab,max_chars=args.chars,doc_cap=args.cap),iter_documents(args.sample),args.tokenizer)
    elapsed=time.monotonic()-start
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 # Linux
    t=ByteLevelBPETokenizer.load(args.tokenizer)
    bytes_=tokens=characters=0
    start=time.monotonic()
    # Calibration only; fixed bounded text slice for all trials of the same experiment.
    for text in iter_documents(args.calibration):
        text=text[:min(10000,1_000_000-characters)]
        if not text: break
        ids=t.encode_ordinary(text)
        if t.decode(ids)!=text: raise ValueError('Round trip failed')
        bytes_+=len(text.encode('utf-8')); tokens+=len(ids); characters+=len(text)
    if not tokens: raise ValueError('Empty calibration')
    dump(Path(args.metrics),dict(vocab_size=len(t.vocab),target_vocab=args.vocab,train_chars=args.chars,
         elapsed_seconds=elapsed,peak_rss_bytes=peak,calibration_chars=characters,calibration_bytes=bytes_,
         calibration_tokens=tokens,bytes_per_token=bytes_/tokens,calibration_encode_decode_seconds=time.monotonic()-start,
         roundtrip=True,tokenizer=file_identity(args.tokenizer),sample=file_identity(args.sample)))


def verify_accepted(marker):
    from .workflow07_check_cloud_readiness import check_plan
    data=read(marker)
    plan=check_plan(data['prepared_config'],4)
    if plan['tokenizer_sha256']!=data['plan']['tokenizer_sha256']:
        raise ValueError('Accepted tokenizer changed')
    for item in data['evidence']:
        if file_identity(item['path'])!=item: raise ValueError('Accepted evidence changed: '+item['path'])
    for item in data['raw_records']:
        if file_identity(item['path'])!={k:item[k] for k in ('path','bytes','sha256')}:
            raise ValueError('Accepted raw provenance changed: '+item['path'])
    print('[REUSE] '+marker.stem,flush=True)
    return data


def prepare_one(root, run, exp, train, heldout, raw_records, split_report, budgets, *,
                audit_workers=1, encoding_workers=1, encoding_threads=8, sampling_workers=1, shard_cache_dir=None):
    from .workflow07_check_cloud_readiness import check_plan
    from Experiment_Settings.config_loader.config_loader import resolve_training_config
    from Step04_training_pipeline.pipeline05_checkpoint import tokenizer_fingerprint
    marker=run/f'{exp}_accepted.json'
    if marker.exists(): return verify_accepted(marker)
    work=Path(mkdtemp(prefix=exp+'_',dir=run)); print(f'[{exp}] {work}',flush=True)
    config= yaml.safe_load((Path('Experiment_Settings/pretraining_configures')/(MODELS[exp]+'.yaml')).read_text(encoding='utf-8'))
    vocab=config['model']['vocab_size']; cap=config['preparation']['tokenizer']['doc_cap']
    if config['preparation'].get('train_limit') is not None or config['preparation'].get('val_limit') is not None:
        raise ValueError('Formal data must not have pilot limits')
    before=[file_identity(p) for p in [*train,*heldout.values()]]
    samples=sample_files(train,work,budgets,cap,workers=sampling_workers)
    trials=[]
    for b,p in samples.items():
        tok=work/f'tokenizer_{b}.json'; metrics=work/f'bpe_{b}.json'
        subprocess.run([sys.executable,'-u','-m',__name__ if __name__!='__main__' else 'Workflows.Phase_B_Base_Model_Scaling.workflow08_prepare_formal_corpus',
                        '--train-worker','--sample',str(p),'--calibration',str(heldout['calibration']), '--tokenizer',str(tok),
                        '--metrics',str(metrics),'--vocab',str(vocab),'--chars',str(b),'--cap',str(cap)],check=True)
        trial=read(metrics); trials.append(trial)
        print(f"[BPE] {exp} {b:,} chars, vocab={trial['vocab_size']}, B/token={trial['bytes_per_token']:.4f}, seconds={trial['elapsed_seconds']:.2f}",flush=True)
    eligible=[t for t in trials if t['vocab_size']==vocab and t['roundtrip']]
    if not eligible: raise ValueError('No trial reached requested vocabulary; increase explicit budgets')
    best=max(eligible,key=lambda t:(t['bytes_per_token'],-t['train_chars']))
    frozen=Path(best['tokenizer']['path'])
    if file_identity(frozen)!=best['tokenizer']: raise ValueError('Selected tokenizer changed')
    dump(work/'tokenizer_trials.json',dict(selection='highest calibration bytes/token among exact-vocab roundtrip-passing trials; ties smaller budget',trials=trials,selected=best))
    if before != [file_identity(p) for p in [*train,*heldout.values()]]: raise ValueError('Sources changed during BPE trials')
    config['preparation']['source'].update(train_source=[str(p) for p in train],val_source=str(heldout['validation']),use_manifest=False,seed=42,download_dir=str(root/'raw'))
    config['preparation']['benchmark_sources']=[str(heldout['calibration']),str(heldout['test'])]
    config['preparation']['tokenizer']['max_chars']=best['train_chars']
    config['output']['root_dir']=str(root/'experiments')
    input_yaml=work/'input.yaml'; input_yaml.write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
    prepared=work/'prepared'
    candidate=prepare_experiment_data(input_yaml,prepared,existing_tokenizer=frozen,
                                      audit_workers=audit_workers, encoding_workers=encoding_workers,
                                      encoding_threads=encoding_threads, shard_cache_dir=shard_cache_dir)
    # Independent audit of eval/val intersection (workflow05 already rejects train contamination).
    audit=read(prepared/'corpus_audit.json')
    if audit['val_benchmark_overlap'] or audit['splits']['benchmark']['duplicate_documents']:
        raise ValueError('Held-out split contamination')
    stats=read(prepared/'dataset_stats.json')
    if tokenizer_fingerprint(prepared/'tokenizer.json')!=best['tokenizer']['sha256']:
        raise ValueError('Frozen tokenizer identity mismatch')
    if before != [file_identity(p) for p in [*train,*heldout.values()]]: raise ValueError('Sources changed during dataset encoding')
    # Keep original template unchanged; propose two data passes for MiniMind only.
    cfg=yaml.safe_load(candidate.read_text(encoding='utf-8'))
    if exp=='EXP001': cfg['budget']['target_tokens']=2*stats['train']['usable_tokens']
    candidate.write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf-8')
    plan=check_plan(candidate,4)
    evidence=[file_identity(p) for p in [split_report,work/'tokenizer_trials.json',input_yaml,candidate,prepared/'dataset_stats.json',prepared/'corpus_audit.json',prepared/'source_manifest.json']]
    # Preserve raw provenance and split artifact identity; data-only readiness, not formal hardware acceptance.
    result=dict(experiment=exp,prepared_config=str(candidate),prepared_dir=str(prepared),raw_records=raw_records,
                plan=plan,stats=stats,selected_tokenizer=best,evidence=evidence,formal_training_frozen=False)
    dump(marker,result)
    print(f'[PASS] {exp} prepared; candidate plan={plan}',flush=True)
    return result


def budgets_value(value):
    result=sorted(set(int(v) for v in value.split(',')))
    if not result or result[0]<=0: raise argparse.ArgumentTypeError('Positive character budgets required')
    return result


def main():
    if len(sys.argv)>1 and sys.argv[1]=='--train-worker':
        p=argparse.ArgumentParser();p.add_argument('--train-worker',action='store_true')
        for key in ('sample','calibration','tokenizer','metrics'): p.add_argument('--'+key,required=True)
        for key in ('vocab','chars','cap'): p.add_argument('--'+key,required=True,type=int)
        train_worker(p.parse_args());return
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id',default='formal_v001');p.add_argument('--mini-budgets',type=budgets_value,default=[5_000_000,10_000_000]);p.add_argument('--fine-budgets',type=budgets_value,default=[10_000_000,20_000_000]);p.add_argument('--only-minimind',action='store_true')
    p.add_argument('--audit-workers', type=int, default=1)
    p.add_argument('--encoding-workers', type=int, default=1)
    p.add_argument('--encoding-threads', type=int, default=8)
    p.add_argument('--sampling-workers', type=int, default=1)
    p.add_argument('--resume-shards', action='store_true')
    args=p.parse_args()
    if min(args.audit_workers,args.encoding_workers,args.encoding_threads,args.sampling_workers)<1:
        p.error('Worker and thread counts must be positive')
    if not args.run_id or Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'): raise ValueError('Invalid run id')
    root=Path(os.environ['LLM_CORPUS_ROOT']).resolve(); run=root/'formal_preparation'/args.run_id;run.mkdir(parents=True,exist_ok=True)
    cache = run/'shard_cache' if args.resume_shards else None
    options = dict(audit_workers=args.audit_workers, encoding_workers=args.encoding_workers,
                   encoding_threads=args.encoding_threads, sampling_workers=args.sampling_workers,
                   shard_cache_dir=cache)
    # Configuration changes require a new run id to avoid mixing accepted artifacts.
    policy=dict(parallel={**options, 'shard_cache_dir':str(cache) if cache else None}, mini_budgets=args.mini_budgets,fine_budgets=args.fine_budgets,seed=42,
                scripts=[file_identity(p) for p in (Path(__file__),Path(__file__).with_name('workflow05_prepare_experiment_data.py'),Path('download_formal_corpus.sh'),
                         Path('Step00_corpus/corpus04_parallel_audit.py'),Path('Step00_corpus/corpus02_reader.py'),
                         Path('Step02_data/data00_config.py'),Path('Step02_data/data07_prepare_dataset.py'),
                         Path('Step02_data/data08_parallel_encoding.py'),Path('Step02_data/data01_preparation.py'),
                         Path('Step02_data/data02_binary_writer.py'),Path('Step02_data/data04_index_builder.py'),
                         Path('Step01_tokenizer/tokenizer02_tokenizer.py'),Path('Step01_tokenizer/tokenizer03_train_bpe.py'),Path('Step01_tokenizer/tokenizer01_bpe_core.py'),
                         Path('Step01_tokenizer/tokenizer04_train_tokenizer.py'),Path('uv.lock'))],templates={exp:file_identity(Path('Experiment_Settings/pretraining_configures')/(model+'.yaml')) for exp,model in MODELS.items()})
    if (run/'policy.json').exists() and read(run/'policy.json')!=policy: raise ValueError('Policy changed; choose a new run id')
    dump(run/'policy.json',policy)
    results={}
    marker=run/'EXP001_accepted.json'
    if marker.exists(): results['EXP001']=verify_accepted(marker)
    else:
        subprocess.run(['bash','download_formal_corpus.sh','first'],check=True)
        paths,records=verify_raw(root,'first')
        split=Path(mkdtemp(prefix='minimind_split_',dir=run))
        train,held=mini_split(paths['pretrain_hq.jsonl'],split)
        mini=[r for r in records if r['candidate_role']=='unsplit']
        if file_identity(paths['pretrain_hq.jsonl'])!={k:mini[0][k] for k in ('path','bytes','sha256')}: raise ValueError('MiniMind raw file changed')
        results['EXP001']=prepare_one(root,run,'EXP001',train,held,mini,split/'split_report.json',args.mini_budgets,**options)
    if not args.only_minimind:
        if not all((run/f'{e}_accepted.json').exists() for e in ('EXP002','EXP003')):
            subprocess.run(['bash','download_formal_corpus.sh','exp003'],check=True)
            paths,records=verify_raw(root,'exp003')
            split=Path(mkdtemp(prefix='fineweb_split_',dir=run))
            train,held=fine_split(paths,split,workers=args.audit_workers,cache_dir=None if cache is None else cache/'audit')
            for r in records:
                if file_identity(r['path'])!={k:r[k] for k in ('path','bytes','sha256')}: raise ValueError('Raw source changed during split')
            for e,n in [('EXP002',80),('EXP003',240)]:
                # Evaluation selection used the union of 240 train files; record all of them as provenance.
                fine_records=[r for r in records if r['candidate_role']!='unsplit']
                results[e]=prepare_one(root,run,e,train[:n],held,fine_records,split/'split_report.json',args.fine_budgets,**options)
        else:
            for e in ('EXP002','EXP003'): results[e]=verify_accepted(run/f'{e}_accepted.json')
    dump(run/('minimind_summary.json' if args.only_minimind else 'final_summary.json'),results)
    # Lightweight backup only: complete dataset and source files are deliberately not duplicated.
    archive=run/('minimind_tokenizer_and_reports.zip' if args.only_minimind else 'tokenizers_and_reports.zip')
    tmp=archive.with_suffix('.zip.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.write(run/'policy.json','policy.json')
        for exp,result in results.items():
            prepared=Path(result['prepared_dir'])
            z.write(prepared/'tokenizer.json',f'{exp}/tokenizer.json')
            z.write(run/f'{exp}_accepted.json',f'{exp}/accepted.json')
            for item in result['evidence']:
                path=Path(item['path']); z.write(path,f'{exp}/{path.name}')
    tmp.replace(archive)
    print('Tokenizer/report backup:',archive,flush=True)
    print('RESULT: PASS — data preparation and candidate plan checks only; no GPT training. Artifacts:',run,flush=True)


if __name__=='__main__': main()
