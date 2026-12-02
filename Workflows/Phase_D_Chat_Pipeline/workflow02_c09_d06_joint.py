"""Multi-experiment C09/D06: 冻结诊断样例、一次模型加载、生成记录、接口检查及确定性自动评分。"""
import argparse
import csv
from dataclasses import asdict
from Evaluation import scoring
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / 'Experiment_Settings/evaluation_protocols/exp001_c09_d06_v2'


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


SHARED = ROOT / 'Experiment_Settings/evaluation_protocols/shared'


def load_protocol(registry=None, *, shared_only=False):
    from Step06_post_training.post01_conversation import normalize_messages
    from Evaluation.experiments import shared
    common=shared('verifiable_chat')
    if (common['protocol_id'],common['quality_gate'],common['cases'],common['turns'],common['generation'])!=('Verifiable_Chat_100_shared_v1','automatic_metrics_only_no_minimum_quality_threshold',100,120,{'max_new_tokens':64,'greedy':True,'temperature':0.8,'top_k':None,'seed':42,'use_kv_cache':True}):
        raise ValueError('Unexpected shared protocol settings')
    if registry is not None:
        from Evaluation.model_registry import verify_entry,registry_experiment
        eid=registry_experiment(registry);entry=verify_entry(registry,'own_sft')
        policy={**common,'protocol_id':eid.upper()+'_Verifiable_Chat_100_v2','experiment_id':eid,'checkpoint_step':entry['step'],'checkpoint_sha256':entry['weights']['sha256'],'tokenizer_sha256':entry['tokenizer']['sha256'],'context_length':entry['context'],'profile_sha256':registry['profile_sha256']}
        prompts=SHARED/'prompts.jsonl'
    elif shared_only:
        policy=common;prompts=SHARED/'prompts.jsonl'
    else:
        # Default EXP001 legacy CLI; preserve original v2 bytes. The profile, not the legacy file,
        # is the immutable authority for actual EXP001 formal assets.
        policy=json.loads((PROTOCOL/'protocol.json').read_text(encoding='utf-8'))
        if policy['protocol_id']!='EXP001_Verifiable_Chat_100_v2' or policy['context_length']!=512:raise ValueError('Unexpected v2 protocol settings')
        for k in ('prompts_sha256','scoring_sha256','cases','turns','template_version','generation','quality_gate'):
            if policy[k]!=common[k]:raise ValueError('Shared diagnostic protocol mismatch')
        prompts=PROTOCOL/'prompts.jsonl'
    if sha(prompts) != policy['prompts_sha256']:
        raise ValueError('Frozen prompts SHA256 mismatch')
    if sha(scoring.__file__) != policy['scoring_sha256']:
        raise ValueError('Frozen scoring SHA256 mismatch')
    cases = [json.loads(line) for line in prompts.read_text(encoding='utf-8').splitlines() if line.strip()]
    ids = set()
    for case in cases:
        if case['id'] in ids or not case['id'] or not case['group']:
            raise ValueError('Duplicate/missing case ID or group')
        ids.add(case['id'])
        if ('messages' in case) == ('user_turns' in case):
            raise ValueError('Specify messages or user_turns')
        if 'messages' in case:
            normalize_messages(case['messages'], for_generation=True)
            n = 1
        else:
            turns = case['user_turns']
            if not isinstance(turns, list) or not turns:
                raise ValueError('Missing continuous turns')
            for turn in turns:
                initial = ([{'role':'system','content':case['system']}] if 'system' in case else [])
                normalize_messages(initial + [{'role':'user','content':turn}], for_generation=True)
            n = len(turns)
        if len(case['checks']) != n or any(not isinstance(x,list) or not x for x in case['checks']):
            raise ValueError('Missing per-turn checks')
        for rules in case['checks']:
            for rule in rules: scoring.validate_rule(rule)
    if len(cases) != policy['cases'] or sum(len(c['checks']) for c in cases) != policy['turns']:
        raise ValueError('Protocol counts mismatch')
    return policy, cases


def preflight(engine, cases, budget):
    from Step07_chat.chat04_context import prepare_chat_context
    length = engine.model.config.context_length
    for case in cases:
        # 连续会话的实际 assistant 历史在生成时才知道；先检查每条 user + system。
        if 'messages' in case:
            conversations = [case['messages']]
        else:
            system = ([{'role':'system','content':case['system']}] if 'system' in case else [])
            conversations = [system + [{'role':'user','content':u}] for u in case['user_turns']]
        for messages in conversations:
            prepare_chat_context(engine.tokenizer, messages, length, budget, trim_history=False)


def interface_checks(engine):
    from Step07_chat.chat04_context import prepare_chat_context
    tokenizer, length = engine.tokenizer, engine.model.config.context_length
    m = lambda role, content: {'role':role,'content':content}
    current = [m('system','Answer briefly.'), m('user','你好。')]
    budget = 8
    a = engine.chat(current, max_new_tokens=budget)
    b = ''.join(engine.stream(current, max_new_tokens=budget))
    long = ' test' * (length * 2)
    history = [current[0], m('user',long), m('assistant','OK'), current[1]]
    trimmed, dropped = prepare_chat_context(tokenizer, history, length, budget)
    expected, _ = prepare_chat_context(tokenizer, current, length, budget)
    def rejects(messages, trim):
        try:
            prepare_chat_context(tokenizer, messages, length, budget, trim_history=trim)
        except ValueError as exc:
            return 'exceeds context' in str(exc)
        return False
    checks = {'stream_equals_chat': a == b, 'oldest_pair_trimmed_system_retained': dropped == 1 and trimmed == expected,
              'strict_history_rejected': rejects(history,False), 'oversized_current_rejected': rejects([m('user',long)],True)}
    return {'checks':checks,'stream_text':b,'chat_text':a,'stream_nonempty':bool(b.strip()),'passed':all(checks.values())}


def evaluate_verifiable_case(engine, case):
    """Actual sampled token metadata; strict context, missing turns remain in denominator."""
    from Step07_chat.chat01_engine import GenerationMetadata
    def run(messages):
        prepared = engine.prepare_chat(messages, trim_history=False)
        metadata = GenerationMetadata()
        response = ''.join(engine.stream_prepared(prepared, metadata))
        return {'messages':messages,'response':response,'metadata':asdict(metadata)}
    if 'messages' in case:
        return run(case['messages'])
    history = [{'role':'system','content':case['system']}] if 'system' in case else []
    result = {'mode':'continuous','turns':[],'status':'completed'}
    for user in case['user_turns']:
        messages = [*history,{'role':'user','content':user}]
        try:
            turn = run(messages)
        except ValueError as exc:
            if 'exceeds context' not in str(exc): raise
            result.update(status='context_overflow',error=str(exc)); break
        result['turns'].append(turn)
        if not turn['response'].strip(): result['status']='empty_response'; break
        history = [*messages,{'role':'assistant','content':turn['response']}]
    return result


def write_scores(out, rows):
    metrics = scoring.summarize(rows)
    for name, selected in [('automatic_scores.jsonl',rows),('failed_cases.jsonl',[r for r in rows if not r['passed']])]:
        (out/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected),encoding='utf-8')
    save(out/'generation_diagnostics.json',metrics['diagnostics'])
    with (out/'category_metrics.csv').open('w',encoding='utf-8',newline='') as f:
        data=[{'group':k,**v} for k,v in metrics['categories'].items()]
        if data:
            writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    return metrics


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--prepare-only', action='store_true')
    ap.add_argument('--registry',type=Path,help='Frozen universal registry; required for EXP002/003')
    ap.add_argument('--checkpoint', type=Path)
    ap.add_argument('--tokenizer', type=Path)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--output-root', type=Path)
    args = ap.parse_args()
    registry=json.loads(args.registry.read_text()) if args.registry else None
    policy, cases = load_protocol(registry)
    if registry is not None:
        entry=registry['models']['own_sft']
        for name,key in [('checkpoint','weights'),('tokenizer','tokenizer')]:
            declared=Path(entry[key]['path']);given=getattr(args,name)
            if given is not None and given.resolve()!=declared.resolve():ap.error('Asset path differs from frozen registry')
            setattr(args,name,declared)
    if args.prepare_only:
        print('C09_D06_PROTOCOL_PREPARED:', policy['cases'], 'cases;', policy['turns'], 'planned turns;',policy['prompts_sha256'])
        return
    if not (args.checkpoint and args.tokenizer and args.output_root):
        ap.error('Require --checkpoint, --tokenizer, --output-root or --prepare-only')
    from Step05_inference_pipeline.inference00_config import InferenceConfig
    from Step06_post_training.post02_chat_template import TEMPLATE_VERSION
    from Step07_chat.chat01_engine import ChatEngine
    import torch
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out = args.output_root.resolve() / stamp
    out.mkdir(parents=True, exist_ok=False)
    if registry is None:
        (out/'protocol.json').write_bytes((PROTOCOL/'protocol.json').read_bytes())
    else:save(out/'protocol.json',policy)
    (out/'prompts.jsonl').write_bytes(((SHARED if registry is not None else PROTOCOL)/'prompts.jsonl').read_bytes())
    report = {'status':'FAILED','protocol_id':policy['protocol_id'],'protocol_sha256':sha(out/'protocol.json'),
              'prompts_sha256':sha(out/'prompts.jsonl'),'workflow_sha256':sha(__file__), 'torch':torch.__version__,
              'quality_policy':'automatic_only_no_threshold','case_count':len(cases),'completed_cases':0}
    report['experiment_id']=policy.get('experiment_id','exp001')
    if args.registry:report['registry_sha256']=sha(args.registry)
    results, rows = [], []
    try:
        ch, th = sha(args.checkpoint), sha(args.tokenizer)
        if registry is None:
            from Evaluation.experiments import profile
            e=profile('exp001')['expected']['own_sft']
            if (policy['checkpoint_sha256'],policy['tokenizer_sha256'],policy['checkpoint_step'])!=(e['weights_sha256'],e['tokenizer_sha256'],e['step']):raise ValueError('EXP001 frozen profile identity mismatch')
        else:
            from Evaluation.model_registry import verify_own_checkpoint
            verify_own_checkpoint(registry,'own_sft')
        if (ch,th,TEMPLATE_VERSION) != (policy['checkpoint_sha256'],policy['tokenizer_sha256'],policy['template_version']):
            raise ValueError('Asset/template identity mismatch')
        # 固定 FP32 加载、关闭 TF32；同一 GPU 上串行运行，不修改 checkpoint。
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        # The published policy records KV cache use, which is built into the generator.
        generation = {name: value for name, value in policy['generation'].items() if name != 'use_kv_cache'}
        engine = ChatEngine(InferenceConfig(checkpoint_path=str(args.checkpoint),
                                            tokenizer_path=str(args.tokenizer), device=args.device, **generation))
        if (engine.checkpoint_step,engine.tokenizer.fingerprint,engine.model.config.context_length) != (policy['checkpoint_step'],th,policy['context_length']):
            raise ValueError('Loaded checkpoint step/tokenizer/context mismatch')
        if registry is not None:
            from dataclasses import asdict
            if asdict(engine.model.config)!=entry['model_config']:raise ValueError('Loaded architecture mismatch')
        report.update(checkpoint_step=engine.checkpoint_step,checkpoint_sha256=ch,tokenizer_sha256=th,template_version=TEMPLATE_VERSION,
                      device=str(next(engine.model.parameters()).device),precision=str(next(engine.model.parameters()).dtype),generation=policy['generation'])
        if next(engine.model.parameters()).dtype != torch.float32:
            raise ValueError('Expected FP32 inference')
        if next(engine.model.parameters()).is_cuda:
            report['gpu'] = torch.cuda.get_device_name(next(engine.model.parameters()).device)
        preflight(engine,cases,policy['generation']['max_new_tokens'])
        report['interface'] = interface_checks(engine)
        if not report['interface']['passed']:
            raise RuntimeError('D06 interface check failed')
        for case in cases:
            result = evaluate_verifiable_case(engine,case)
            results.append({'case_id':case['id'],'group':case['group'],**result})
            rows.extend(scoring.score_case(case,result))
            report['completed_cases'] += 1
            save(out/'chat_generation.json',{'generations':results})
            print('CASE RECORDED:',case['id'],flush=True)
        report['empty_turns'] = sum(r['execution_status']=='empty_response' for r in rows)
        report['not_generated_turns'] = sum(r['execution_status']=='not_generated' for r in rows)
        report['metrics'] = write_scores(out,rows)
        if len(rows) != policy['turns']: raise RuntimeError('Incomplete evaluation denominator')
        report['status'] = 'C09_D06_INTERFACE_PASS_AUTOMATED_EVALUATION_COMPLETE'
    except Exception as exc:
        report['error'] = str(exc)
        raise
    finally:
        if rows and report['status']=='FAILED':
            write_scores(out, rows)
        save(out/'report.json',report)
        print(report['status'], '\nEvidence:',out,flush=True)


if __name__ == '__main__':
    main()
