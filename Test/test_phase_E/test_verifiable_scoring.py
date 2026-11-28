import json
import pytest
from Evaluation import scoring
from Workflows.Phase_D_Chat_Pipeline import workflow02_c09_d06_joint as joint

@pytest.mark.parametrize('text,passed',[('12',True),(' 12\n',True),('答案是12。',False),('012',False),('12\n13',False)])
def test_exact(text,passed):
    assert scoring.check({'kind':'exact','answers':['12']},text)==passed

@pytest.mark.parametrize('text,passed',[('{"ok":true}',True),('{"ok":1}',False),('{"ok":false,"ok":true}',False),('```json\n{"ok":true}\n```',False),('{"ok":true,"extra":0}',False),('{"ok":NaN}',False)])
def test_json_type_duplicate_strict(text,passed):
    assert scoring.check({'kind':'json','value':{'ok':True}},text)==passed


def test_lines_and_constraints():
    rules=[{'kind':'lines','lines':['a','b','c']},{'kind':'line_count','value':3}]
    assert all(scoring.check(r,'a\nb\nc') for r in rules)
    assert not scoring.check(rules[0],'a\nc\nb')
    assert scoring.check({'kind':'contains','value':'蓝'},'蓝色')
    assert scoring.check({'kind':'forbidden','value':'blue'},'红色')
    assert scoring.check({'kind':'prefix','value':'Start'},'Start now')
    assert scoring.check({'kind':'suffix','value':'END'},'Say END')


def test_continuous_strict_denominator_and_diagnostics():
    case={'id':'x','group':'g','user_turns':['1','2','3'],'checks':[[{'kind':'exact','answers':['OK']}],[{'kind':'exact','answers':['OK']}],[{'kind':'exact','answers':['蓝']}]]}
    rows=list(scoring.score_case(case,{'turns':[{'response':'OK','metadata':{'finish_reason':'stop'}},{'response':'','metadata':{'finish_reason':'length'}}]}))
    report=scoring.summarize(rows)
    assert report['overall']['passed_cases']==0 and report['overall']['passed_turns']==1 and report['overall']['turns']==3
    assert report['overall']['instruction_rate']==pytest.approx(1/3)
    assert report['diagnostics']['finish_reasons']=={'stop':1,'length':1}
    assert report['diagnostics']['execution_status']=={'generated':1,'empty_response':1,'not_generated':1}


def test_all_frozen_rules_have_passing_witness():
    policy,cases=joint.load_protocol()
    for case in cases:
        responses=[]
        for rules in case['checks']:
            rule=rules[0]
            text=rule['answers'][0] if rule['kind']=='exact' else '\n'.join(rule['lines']) if rule['kind']=='lines' else json.dumps(rule['value'],ensure_ascii=False)
            responses.append({'response':text})
        rows=list(scoring.score_case(case,responses[0] if 'messages' in case else {'turns':responses}))
        assert all(r['passed'] for r in rows),case['id']
    assert policy['cases']==100 and policy['turns']==120
