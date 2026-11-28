"""E04: reuse own formal v2 outputs; reference/native and controlled plain conditions."""
from pathlib import Path
from .protocol import sha,read,ROOT,CONTEXT
SHARED_PROTOCOL=ROOT/'Experiment_Settings/evaluation_protocols/shared/verifiable_chat.json'
from . import scoring
from Workflows.Phase_D_Chat_Pipeline import workflow02_c09_d06_joint as joint


def verify_joint(run,registry=None,registry_path=None):
    run=Path(run);report=read(run/'report.json')
    # Old EXP001 v2 entrypoint remains reusable; registry-bound runs verify the derived policy.
    bound=report.get('registry_sha256') is not None
    if bound and (registry is None or registry_path is None or report['registry_sha256']!=sha(registry_path)):raise ValueError('Joint registry identity mismatch')
    if registry is not None and registry.get('experiment_id')!='exp001' and not bound:raise ValueError('Future experiment requires registry-bound joint run')
    policy,cases=joint.load_protocol(registry if bound else None)
    if report.get('experiment_id','exp001')!=policy.get('experiment_id','exp001'):raise ValueError('Joint experiment identity mismatch')
    if not bound:
        from .experiments import profile
        e=profile('exp001')['expected']['own_sft']
        if (policy['checkpoint_sha256'],policy['tokenizer_sha256'],policy['checkpoint_step'])!=(e['weights_sha256'],e['tokenizer_sha256'],e['step']):raise ValueError('EXP001 frozen profile identity mismatch')
    if report['status']!='C09_D06_INTERFACE_PASS_AUTOMATED_EVALUATION_COMPLETE' or not report['interface']['passed']: raise ValueError('Formal joint v2 result not complete')
    if (report['checkpoint_sha256'],report['tokenizer_sha256'],report['checkpoint_step'],report['template_version'],report['precision'])!=(policy['checkpoint_sha256'],policy['tokenizer_sha256'],policy['checkpoint_step'],policy['template_version'],'torch.float32'): raise ValueError('Joint asset/precision mismatch')
    if report['protocol_sha256']!=sha(run/'protocol.json') or report['prompts_sha256']!=policy['prompts_sha256'] or report['generation']!=policy['generation'] or report['completed_cases']!=policy['cases'] or report['workflow_sha256']!=sha(joint.__file__): raise ValueError('Joint protocol mismatch')
    if read(run/'protocol.json')!=policy or sha(run/'prompts.jsonl')!=policy['prompts_sha256']:raise ValueError('Joint archived protocol mismatch')
    if registry is not None:
        from .model_registry import verify_entry
        e=verify_entry(registry,'own_sft')
        if (e['weights']['sha256'],e['tokenizer']['sha256'],e['step'],e['context'])!=(policy['checkpoint_sha256'],policy['tokenizer_sha256'],policy['checkpoint_step'],policy['context_length']):raise ValueError('Registry differs from joint evidence')
    raw=read(run/'chat_generation.json')['generations']
    if [x['case_id'] for x in raw]!=[c['id'] for c in cases] or any(r['group']!=c['group'] for c,r in zip(cases,raw)): raise ValueError('Joint raw results mismatch')
    rows=[r for c,result in zip(cases,raw) for r in scoring.score_case(c,result)]
    if len(rows)!=policy['turns'] or scoring.summarize(rows)!=report['metrics']: raise ValueError('Joint score mismatch')
    import json
    if [json.loads(s) for s in (run/'automatic_scores.jsonl').read_text().splitlines()]!=rows: raise ValueError('Joint per-turn records mismatch')
    return {'status':'CHAT_AUTOMATED_EVALUATION_COMPLETE','model_id':'own_sft','mode':'native_chat','evaluation_context':policy['context_length'],'diagnostic_protocol_sha256':sha(SHARED_PROTOCOL),'metrics':report['metrics'],'source':{name:sha(run/name) for name in ('report.json','chat_generation.json','automatic_scores.jsonl','protocol.json','prompts.jsonl')},'rows':rows,'generations':raw}


def reference_case(adapter,case,budget):
    if 'messages' in case:
        try: return adapter.chat_turn(case['messages'],budget)
        except ValueError as e:
            if 'exceeds context' not in str(e): raise
            return {'messages':case['messages'],'response':'','error':str(e)}
    history=[{'role':'system','content':case['system']}] if case.get('system') else []
    result={'turns':[],'status':'completed'}
    for user in case['user_turns']:
        messages=[*history,{'role':'user','content':user}]
        try: turn=adapter.chat_turn(messages,budget)
        except ValueError as e:
            if 'exceeds context' not in str(e): raise
            result.update(status='context_overflow',error=str(e));break
        result['turns'].append(turn)
        if not turn['response'].strip(): result['status']='empty_response';break
        history=[*messages,{'role':'assistant','content':turn['response']}]
    return result


def evaluate_adapter(adapter,model_id,mode):
    policy,cases=joint.load_protocol(shared_only=True);budget=policy['generation']['max_new_tokens'];rows=[];raw=[]
    if mode=='plain_text':
        if model_id not in ('own_base','own_sft'): raise ValueError('Controlled plain-text diagnostic only for own Base/SFT')
        cases=[c for c in cases if 'messages' in c and len(c['messages'])==1]
        if hasattr(adapter,'context'):
            if adapter.context<CONTEXT:raise ValueError('Model context below common diagnostic cap')
            adapter.context=CONTEXT
    elif mode=='native_chat':
        if model_id!='reference_chat': raise ValueError('Reuse formal own SFT v2; native reference only')
    else: raise ValueError('Unknown evaluation mode')
    for case in cases:
        if mode=='plain_text':
            prompt='User: '+case['messages'][0]['content']+'\nAssistant:'
            result={'messages':case['messages'],'plain_prompt':prompt,'response':adapter.generate_text(prompt,budget)}
        else: result=reference_case(adapter,case,budget)
        raw.append({'case_id':case['id'],'group':case['group'],**result});rows.extend(scoring.score_case(case,result))
    return {'status':'CHAT_AUTOMATED_EVALUATION_COMPLETE','model_id':model_id,'mode':mode,'evaluation_context':getattr(adapter,'context',None),'diagnostic_protocol_sha256':sha(SHARED_PROTOCOL),'metrics':scoring.summarize(rows),'rows':rows,'generations':raw,'note':'Native chat and plain-text conditions are separate. Strict answer checks; no subjective naturalness score.'}
