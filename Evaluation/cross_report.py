"""Compare reports only when their common protocols match; no combined quality score."""
import csv
from pathlib import Path
from .protocol import read,sha,write_new
from .experiments import EXPERIMENTS


def checked_report(directory):
    d=Path(directory);manifest={}
    for line in (d/'SHA256SUMS.txt').read_text().splitlines():
        h,name=line.split(maxsplit=1);name=name.strip()
        if name not in ('report.json','report.md') or name in manifest:raise ValueError('Unexpected report checksum entry')
        manifest[name]=h
    if set(manifest)!={'report.json','report.md'} or any(sha(d/n)!=h for n,h in manifest.items()):raise ValueError('Report checksum mismatch')
    r=read(d/'report.json')
    if r['experiment_id'] not in EXPERIMENTS or r['no_human_or_llm_judge'] is not True or r['quality_threshold'] is not None or r['status'] not in ('E_PARTIAL_EVIDENCE','E_AUTOMATED_EVALUATION_COMPLETE'):raise ValueError('Unsupported report')
    return r,manifest['report.json']


def cross_report(directories,output):
    reports={};sources={}
    for d in directories:
        r,h=checked_report(d);eid=r['experiment_id']
        if eid in reports:raise ValueError('Duplicate experiment report')
        reports[eid]=r;sources[eid]={'path':str(Path(d).resolve()),'sha256':h,'status':r['status']}
    if len(reports)<2:raise ValueError('Need at least two experiments')
    same_standard=len({r['protocol_sha256'] for r in reports.values()})==1
    same_shared=all(r['shared_sha256']==next(iter(reports.values()))['shared_sha256'] for r in reports.values())
    envs=[r['comparison']['engine_environment'] for r in reports.values()];same_engine=same_shared and len({r['protocol_sha256'] for r in reports.values()})==1 and all(e is not None and e==envs[0] for e in envs)
    standard_env=[r['comparison']['standard_environment'] for r in reports.values()];same_standard=same_standard and all(e is not None and e==standard_env[0] for e in standard_env)
    candidates=[]
    def add(eid,kind,condition,model,metric,value,n=None,context=None,prompt_tokens=None):
        if value is not None:candidates.append({'experiment':eid,'kind':kind,'condition':condition,'model':model,'metric':metric,'value':value,'n':n,'context':context,'prompt_tokens':prompt_tokens})
    for eid,r in sorted(reports.items()):
        c=r['comparison']
        if same_standard:
            for m,tasks in c['standard'].items():
                for t,v in tasks.items():
                    for metric in ('accuracy','normalized_accuracy'):add(eid,'standard',t,m,metric,v.get(metric),v['n'])
        if same_shared:
            for name,v in c['generation'].items():
                mode,m=name.split('/');metrics=v['metrics']
                for metric in ('strict_case_rate','instruction_rate'):add(eid,'generation',mode,m,metric,metrics.get(metric),metrics['cases'],context=v['context'])
        if same_engine:
            for m,conditions in c['engine'].items():
                for v in conditions:
                    condition=f"{v['kind']}/{v['label']}/out{v['output_budget']}"
                    for key in ('ttft_seconds','total_seconds','decode_tokens_per_second','peak_allocated_bytes'):
                        for quantile in ('p50','p95'):
                            stats=v['statistics'].get(key)
                            if stats:add(eid,'engine',condition,m,key+'_'+quantile,stats[quantile],prompt_tokens=v['prompt_tokens'])
    # Do not label an isolated observation as a cross-experiment comparison.
    from collections import defaultdict
    observed=defaultdict(set)
    def key(r):return tuple(r[k] for k in ('kind','condition','model','metric'))
    for r in candidates:observed[key(r)].add(r['experiment'])
    rows=[r for r in candidates if len(observed[key(r)])>=2]
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    summary={'status':'CROSS_REPORT_WITH_COMPATIBLE_CONDITIONS' if rows else 'CROSS_REPORT_NO_COMPARABLE_CONDITIONS','experiments':sources,'comparability':{'standard_same_frozen_protocol_and_environment':same_standard,'generation_same_shared_data_rules':same_shared,'engine_same_shared_workload_and_environment':same_engine},'missing_experiments':sorted(set(EXPERIMENTS)-set(reports)),'no_human_or_llm_judge':True,'rows':rows,'limitations':['Reports are checksum-verified summaries, not independent reruns.','Native chat uses model-specific context/template; plain-text conditions use common cap.','Historical BPB/PPL excluded from cross-experiment metrics unless a separately frozen common-text comparison exists.','System differences cannot be attributed solely to model size.']}
    write_new(out/'report.json',summary)
    with (out/'comparison.csv').open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['experiment','kind','condition','model','metric','value','n','context','prompt_tokens']);w.writeheader();w.writerows(rows)
    lines=['# Cross-experiment D-Lite-V report','',summary['status'],'','| Experiment | Status |','|---|---|']+[f"| {e} | {v['status']} |" for e,v in sorted(sources.items())]+['','## Comparability','']+[f'- {k}: {v}' for k,v in summary['comparability'].items()]+['','Metrics are in comparison.csv. Missing or incompatible conditions are not scored or ranked.','']+['- '+x for x in summary['limitations']]
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (out/'SHA256SUMS.txt').write_text(''.join(f'{sha(out/n)}  {n}\n' for n in ('report.json','report.md','comparison.csv')))
    return summary
