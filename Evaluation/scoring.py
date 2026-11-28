"""Deterministic, predeclared checks; never a semantic judge."""
import json
from collections import Counter, defaultdict


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key')
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError('Nonstandard JSON constant: '+value)


def _same(a, b):
    if type(a) is not type(b): return False
    if isinstance(a, dict): return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list): return len(a) == len(b) and all(_same(x,y) for x,y in zip(a,b))
    return a == b


def check(rule, text):
    kind = rule['kind']; text = text.strip()
    if kind == 'exact': return text in rule['answers']
    if kind == 'lines': return text.splitlines() == rule['lines']
    if kind == 'contains': return rule['value'] in text
    if kind == 'forbidden': return rule['value'] not in text
    if kind == 'prefix': return text.startswith(rule['value'])
    if kind == 'suffix': return text.endswith(rule['value'])
    if kind == 'line_count': return len(text.splitlines()) == rule['value']
    if kind == 'json':
        try: return _same(json.loads(text, object_pairs_hook=_unique, parse_constant=_reject_constant), rule['value'])
        except (ValueError, TypeError, RecursionError): return False
    raise ValueError(f'Unknown checker: {kind}')


def validate_rule(rule):
    kind = rule['kind']
    key = {'exact':'answers','lines':'lines','contains':'value','forbidden':'value','prefix':'value','suffix':'value','line_count':'value','json':'value'}[kind]
    if set(rule) != {'kind',key}: raise ValueError('Unexpected checker fields')
    v = rule[key]
    if kind in ('exact','lines') and (not isinstance(v,list) or not v or any(not isinstance(x,str) or not x.strip() for x in v)): raise ValueError('Invalid answer list')
    if kind in ('contains','forbidden','prefix','suffix') and (not isinstance(v,str) or not v): raise ValueError('Invalid text rule')
    if kind == 'line_count' and (type(v) is not int or v < 1): raise ValueError('Invalid count')
    if kind == 'json': json.dumps(v,allow_nan=False)


def score_case(case, result):
    actual = [result] if 'messages' in case else result['turns']
    if len(actual)>len(case['checks']): raise ValueError('Unexpected extra turns')
    for i, rules in enumerate(case['checks']):
        turn = actual[i] if i < len(actual) else None
        text = turn['response'] if turn else ''
        status = 'not_generated' if turn is None else ('generated' if text.strip() else 'empty_response')
        checks = [dict(rule=r, passed=(status=='generated' and check(r,text))) for r in rules]
        meta = turn.get('metadata',{}) if turn else {}
        words = list(text.strip())  # Unicode character 4-grams, not token n-grams
        grams = [tuple(words[j:j+4]) for j in range(max(0,len(words)-3))]
        yield dict(case_id=case['id'],group=case['group'],turn=i+1,response=text,execution_status=status,
                   checks=checks,passed=all(c['passed'] for c in checks),metadata=meta,
                   repeated_char_4grams=len(grams)-len(set(grams)),char_4grams=len(grams),
                   replacement_chars=text.count('\ufffd'),special_token_leakage=any(s in text for s in ('<|bos|>','<|assistant_end|>','<|assistant_start|>','<|user_start|>','<|user_end|>','<|im_start|>','<|im_end|>')))


def summarize(rows):
    groups = defaultdict(list)
    for r in rows: groups[r['group']].append(r)
    def metrics(rs):
        cases=defaultdict(list)
        for r in rs: cases[r['case_id']].append(r['passed'])
        checks=[c['passed'] for r in rs for c in r['checks']]
        return dict(cases=len(cases),turns=len(rs),passed_turns=sum(r['passed'] for r in rs),passed_cases=sum(all(v) for v in cases.values()),checks=len(checks),passed_checks=sum(checks),
                    strict_case_rate=sum(all(v) for v in cases.values())/len(cases) if cases else None,
                    instruction_rate=sum(checks)/len(checks) if checks else None)
    statuses=Counter(r['execution_status'] for r in rows)
    finishes=Counter(r['metadata'].get('finish_reason','unknown') for r in rows if r['execution_status']!='not_generated')
    return {'overall':metrics(rows),'categories':{k:metrics(v) for k,v in sorted(groups.items())},'diagnostics':dict(execution_status=dict(statuses),finish_reasons=dict(finishes),replacement_chars=sum(r['replacement_chars'] for r in rows),special_token_leakage_turns=sum(r['special_token_leakage'] for r in rows),repeated_char_4grams=sum(r['repeated_char_4grams'] for r in rows),char_4grams=sum(r['char_4grams'] for r in rows))}
