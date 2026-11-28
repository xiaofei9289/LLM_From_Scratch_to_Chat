"""E06: aggregate only compatible machine-scored evidence, no composite quality score."""
from pathlib import Path
from .protocol import read,sha,write_new,source_hashes,ROOT,PROTOCOL_ID,CONTEXT
from .experiments import shared_hashes
from .model_registry import registry_experiment
from .evidence import historical_evidence
from .model_registry import IDS


def aggregate(protocol_path,registry_path,artifacts,output_dir):
    protocol,registry=read(protocol_path),read(registry_path)
    eid=registry_experiment(registry)
    if protocol['protocol_id']!=PROTOCOL_ID or protocol['shared_sha256']!=shared_hashes() or protocol['source_sha256']!=source_hashes() or protocol['diagnostic_protocol_sha256']!=sha(ROOT/'Experiment_Settings/evaluation_protocols/shared/verifiable_chat.json'):
        raise ValueError('Report protocol/source identity mismatch')
    ph,rh=sha(protocol_path),sha(registry_path);records={};hashes={}
    for path in artifacts:
        data=read(path);status=data.get('status');model=data.get('model_id')
        if data.get('experiment_id')!=eid or model not in IDS or registry['models'][model].get('status')=='unavailable': raise ValueError('Unexpected/unavailable model result')
        if data.get('model_identity')!=registry['models'][model] or data.get('registry_sha256')!=rh: raise ValueError('Result model registry mismatch')
        if status=='STANDARD_SUBSET_EVALUATION_COMPLETE':
            key=('standard',model)
            if data['protocol_sha256']!=ph or set(data['results']['samples'])!=set(protocol['tasks']): raise ValueError('Result standard protocol mismatch')
            from .protocol import digest
            for task,manifest in protocol['tasks'].items():
                if [digest(x['doc']) for x in data['results']['samples'][task]]!=[r['doc_sha256'] for r in manifest['records']]: raise ValueError('Result sample mismatch')
        elif status=='CHAT_AUTOMATED_EVALUATION_COMPLETE':
            key=(data['mode'],model)
            if data['diagnostic_protocol_sha256']!=protocol['diagnostic_protocol_sha256']: raise ValueError('Result chat protocol mismatch')
            from . import scoring
            from Workflows.Phase_D_Chat_Pipeline import workflow02_c09_d06_joint as joint
            policy,cases=joint.load_protocol(shared_only=True)
            if data['mode']=='plain_text' and model in ('own_base','own_sft'): cases=[c for c in cases if 'messages' in c and len(c['messages'])==1]
            elif data['mode']!='native_chat' or model not in ('own_sft','reference_chat'): raise ValueError('Unknown chat condition')
            expected_context=CONTEXT if data['mode']=='plain_text' else registry['models'][model]['context']
            if data['evaluation_context']!=expected_context:raise ValueError('Chat evaluation context mismatch')
            if [r['case_id'] for r in data['generations']]!=[c['id'] for c in cases]: raise ValueError('Chat case identity mismatch')
            rows=[r for c,g in zip(cases,data['generations']) for r in scoring.score_case(c,g)]
            if rows!=data['rows'] or scoring.summarize(rows)!=data['metrics']: raise ValueError('Chat score mismatch')
        elif status=='ENGINE_BENCHMARK_COMPLETE':
            key=('engine',model)
            if data['protocol_sha256']!=ph: raise ValueError('Engine protocol mismatch')
            from .benchmark import TOKEN_LENGTHS,OUTPUT_LENGTHS,TEXTS
            expected={(kind,str(label),b) for kind,labels in [('token_length',TOKEN_LENGTHS),('common_text',TEXTS)] for label in labels for b in OUTPUT_LENGTHS}
            if {(r['kind'],r['label'],r['output_budget']) for r in data['rows']}!=expected or len(data['rows'])!=len(expected) or data['warmup']!=5 or data['repeat']!=20 or not data['device'].startswith('cuda') or any(len(r['trials'])!=20 for r in data['rows']): raise ValueError('Not formal engine benchmark')
        else: raise ValueError('Unsupported/incomplete evidence')
        if key in records: raise ValueError('Duplicate model/condition evidence')
        records[key]=data;hashes['/'.join(key)]={'path':str(path),'sha256':sha(path)}
    engines=[r for k,r in records.items() if k[0]=='engine']
    if engines and any(r['environment']!=engines[0]['environment'] for r in engines): raise ValueError('Engine comparison environment differs')
    standards=[r for k,r in records.items() if k[0]=='standard']
    if standards and any((r['versions'],r['device'])!=(standards[0]['versions'],standards[0]['device']) for r in standards): raise ValueError('Standard comparison environment differs')
    required={('standard',m) for m in IDS}|{('engine',m) for m in IDS}|{('native_chat','own_sft'),('native_chat','reference_chat'),('plain_text','own_base'),('plain_text','own_sft')}
    missing=sorted('/'.join(x) for x in required-records.keys());history=historical_evidence(eid,registry)
    # Historical evidence is required for a full lifecycle report; never fabricate missing metrics.
    for name in ('B09','C09'):
        if history.get(name) is None:missing.append('historical/'+name)
    comparison={'standard':{},'generation':{},'engine':{},'standard_environment':None,'engine_environment':None}
    for (kind,m),data in records.items():
        if kind=='standard':
            comparison['standard_environment']={'versions':data['versions'],'device':data['device']}
            comparison['standard'][m]={t:{'accuracy':data['results']['results'][t].get('acc,none'),'normalized_accuracy':data['results']['results'][t].get('acc_norm,none'),'n':len(samples)} for t,samples in data['results']['samples'].items()}
        elif kind in ('native_chat','plain_text'):
            comparison['generation'][kind+'/'+m]={'context':data['evaluation_context'],'metrics':data['metrics']['overall']}
        elif kind=='engine':
            comparison['engine_environment']=data['environment'];comparison['engine'][m]=[{k:r[k] for k in ('kind','label','prompt_tokens','output_budget','statistics')} for r in data['rows']]
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=False)
    summary={'experiment_id':eid,'profile_sha256':registry['profile_sha256'],'shared_sha256':protocol['shared_sha256'],'comparison':comparison,'status':'E_AUTOMATED_EVALUATION_COMPLETE' if not missing else 'E_PARTIAL_EVIDENCE','missing':missing,'protocol_sha256':ph,'registry_sha256':rh,'artifacts':hashes,'historical':history,'no_human_or_llm_judge':True,'quality_threshold':None}
    write_new(out/'report.json',summary)
    b,c=history['B09'],history['C09'];lines=[f'# {eid.upper()} D-Lite-V automated evaluation', '', f"Status: `{summary['status']}` (completion is not a quality threshold).", '', '## Historical measured evidence (not rerun)', '']
    if b:lines.append(f"B09 BPB: own {b['own_bpb']:.9f}, reference {b['reference_bpb']:.9f}; common documents {b['common_scored_documents']}, bytes {b['scored_utf8_bytes']}.")
    else:lines.append('B09 evidence unavailable; no score inferred.')
    if c:lines.append(f"C09 Assistant NLL {c['assistant_loss']:.9f}, PPL {c['assistant_ppl']:.9f}; native PPL is not cross-comparable.")
    else:lines.append('C09 evidence unavailable; no score inferred.')
    lines+=['', '## Standard fixed-subset MCQ', '', '| Model | Task | Accuracy | Normalized accuracy | n |', '|---|---|---:|---:|---:|']
    for (kind,m),data in sorted(records.items()):
        if kind!='standard':continue
        for task,samples in sorted(data['results']['samples'].items()):
            r=data['results']['results'][task];lines.append(f"| {m} | {task} | {r.get('acc,none','NA')} | {r.get('acc_norm,none','NA')} | {len(samples)} |")
    lines+=['','## Verifiable generation','','| Mode | Model | Strict cases | Passed turns | Rule pass rate |','|---|---|---:|---:|---:|']
    for (kind,m),data in sorted(records.items()):
        if kind not in ('native_chat','plain_text'):continue
        r=data['metrics']['overall'];lines.append(f"| {kind} | {m} | {r['passed_cases']}/{r['cases']} | {r['passed_turns']}/{r['turns']} | {r['instruction_rate']:.4f} |")
    lines+=['','## Engine-level timing (not HTTP)','','| Model | Prompt condition | Actual prompt tokens | Output tokens | TTFT p50 (s) | Decode p50 (tokens/s) |','|---|---|---:|---:|---:|---:|']
    for (kind,m),data in sorted(records.items()):
        if kind!='engine':continue
        for r in data['rows']:
            s=r['statistics'];lines.append(f"| {m} | {r['kind']}/{r['label']} | {r['prompt_tokens']} | {r['output_budget']} | {s['ttft_seconds']['p50']:.6f} | {s['decode_tokens_per_second']['p50']:.2f} |")
    lines+=['','## Missing evidence','',*[f'- {m}' for m in missing],'','## Interpretation','', 'No subjective scoring or judge. Fixed diagnostic cases are not an official IFEval score. MCQ subsets are not full leaderboard scores; tokenizer and training exposure differ. Strict match may penalize valid paraphrases. Timing uses fixed output lengths, not natural stop behavior. Historical human artefacts are excluded. Open-ended naturalness and creativity are not measured.']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (out/'SHA256SUMS.txt').write_text(''.join(f'{sha(out/n)}  {n}\n' for n in ('report.json','report.md')))
    return summary
