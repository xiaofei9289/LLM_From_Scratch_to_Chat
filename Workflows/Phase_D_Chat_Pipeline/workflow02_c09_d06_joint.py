"""EXP001 C09/D06: 冻结诊断样例、一次模型加载、生成记录、接口检查及人工评分表。"""
import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / 'Experiment_Settings/evaluation_protocols/exp001_c09_d06'


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load_protocol():
    from Step06_post_training.post01_conversation import normalize_messages
    policy = json.loads((PROTOCOL / 'protocol.json').read_text(encoding='utf-8'))
    prompts = PROTOCOL / 'prompts.jsonl'
    if sha(prompts) != policy['prompts_sha256']:
        raise ValueError('Frozen prompts SHA256 mismatch')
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
        if len(case['criteria']) != n or any(not isinstance(x,str) or not x.strip() for x in case['criteria']):
            raise ValueError('Missing per-turn criteria')
    if len(cases) != policy['cases'] or sum(len(c['criteria']) for c in cases) != policy['turns']:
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


def review_rows(case, result):
    if 'messages' in case:
        turns = [result]
    else:
        turns = result['turns']
    for i, criterion in enumerate(case['criteria']):
        actual = turns[i] if i < len(turns) else None
        yield {'case_id':case['id'],'group':case['group'],'turn':i+1,
               'messages':json.dumps(actual['messages'],ensure_ascii=False) if actual else '',
               'response':actual['response'] if actual else '', 'criterion':criterion,
               'execution_status':('not_generated' if actual is None else 'generated' if actual['response'].strip() else 'empty_response'),
               'task_score_0_1_2':'','language_score_0_1_2':'','stability_score_0_1_2':'','review_comment':''}


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--prepare-only', action='store_true')
    ap.add_argument('--checkpoint', type=Path)
    ap.add_argument('--tokenizer', type=Path)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--output-root', type=Path)
    args = ap.parse_args()
    policy, cases = load_protocol()
    if args.prepare_only:
        print('C09_D06_PROTOCOL_PREPARED:', policy['cases'], 'cases;', policy['turns'], 'planned turns;',policy['prompts_sha256'])
        return
    if not (args.checkpoint and args.tokenizer and args.output_root):
        ap.error('Require --checkpoint, --tokenizer, --output-root or --prepare-only')
    from Step05_inference_pipeline.inference00_config import InferenceConfig
    from Step06_post_training.post02_chat_template import TEMPLATE_VERSION
    from Step07_chat.chat01_engine import ChatEngine
    from Step07_chat.chat03_evaluate import evaluate_case
    import torch
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out = args.output_root.resolve() / stamp
    out.mkdir(parents=True, exist_ok=False)
    for name in ('protocol.json','prompts.jsonl'):
        (out/name).write_bytes((PROTOCOL/name).read_bytes())
    report = {'status':'FAILED','protocol_id':policy['protocol_id'],'protocol_sha256':sha(out/'protocol.json'),
              'prompts_sha256':sha(out/'prompts.jsonl'),'workflow_sha256':sha(__file__), 'torch':torch.__version__,
              'quality_review':'pending','case_count':len(cases),'completed_cases':0}
    results, rows = [], []
    try:
        ch, th = sha(args.checkpoint), sha(args.tokenizer)
        if (ch,th,TEMPLATE_VERSION) != (policy['checkpoint_sha256'],policy['tokenizer_sha256'],policy['template_version']):
            raise ValueError('EXP001 asset/template identity mismatch')
        # 固定 FP32 加载、关闭 TF32；同一 GPU 上串行运行，不修改 checkpoint。
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        engine = ChatEngine(InferenceConfig(checkpoint_path=str(args.checkpoint),tokenizer_path=str(args.tokenizer),device=args.device,**policy['generation']))
        if (engine.checkpoint_step,engine.tokenizer.fingerprint,engine.model.config.context_length) != (policy['checkpoint_step'],th,policy['context_length']):
            raise ValueError('Loaded checkpoint step/tokenizer/context mismatch')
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
            result = evaluate_case(engine,case)
            results.append({'case_id':case['id'],'group':case['group'],**result})
            rows.extend(review_rows(case,result))
            report['completed_cases'] += 1
            save(out/'chat_generation.json',{'generations':results})
            print('CASE RECORDED:',case['id'],flush=True)
        report['empty_turns'] = sum(r['execution_status']=='empty_response' for r in rows)
        report['not_generated_turns'] = sum(r['execution_status']=='not_generated' for r in rows)
        report['status'] = 'C09_D06_INTERFACE_PASS_QUALITY_REVIEW_PENDING'
    except Exception as exc:
        report['error'] = str(exc)
        raise
    finally:
        if rows:
            with (out/'human_review.csv').open('w',encoding='utf-8-sig',newline='') as file:
                writer=csv.DictWriter(file,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        save(out/'report.json',report)
        print(report['status'], '\nEvidence:',out,flush=True)


if __name__ == '__main__':
    main()
