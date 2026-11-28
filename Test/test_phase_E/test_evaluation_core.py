import json
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from Evaluation.adapters.base import ModelAdapter
from Evaluation.protocol import TASKS,build_manifest,write_new,sha,source_hashes,ROOT,PROTOCOL_ID
from Evaluation.experiments import shared_hashes,profile_sha
from Evaluation.evidence import historical_evidence,b09_members,B09,BASE_SHA,SFT_SHA,TOK_SHA
from Evaluation.model_registry import asset,verify_entry
from Evaluation.benchmark import run,summarize
from Evaluation.chat import evaluate_adapter,reference_case
from Evaluation.report import aggregate
from Test.test_phase_C.test_phasec01_sft import tiny_model


class TinyAdapter(ModelAdapter):
    def __init__(self,context=32):
        super().__init__();self.context=context;self.bos=256;self.eos=260
        torch.manual_seed(42);self.model=tiny_model(265,context).eval()
    def encode(self,text):return list(text.encode())
    def decode(self,ids):return bytes(ids).decode(errors='replace')
    def logits(self,ids):return self.model(ids)
    def stream_ids(self,ids,budget,stop=False):
        from Step05_inference_pipeline.inference03_generator import stream_token_ids
        return stream_token_ids(self.model,ids,max_new_tokens=budget,greedy=True,forbidden_token_ids=list(range(256,265)),use_kv_cache=True)


def test_conditional_multitoken_alignment_against_manual():
    a=TinyAdapter();ctx,target=a.encode_pair('A ','BC')
    assert ctx==[256,65] and target==[32,66,67]
    with torch.inference_mode():
        logits=a.model(torch.tensor([[256,65,32,66]]))[0,1:4].log_softmax(-1)
        expected=sum(logits[i,t].item() for i,t in enumerate(target))
    result,greedy=a.loglikelihood('A ','BC')
    assert result==pytest.approx(expected,abs=1e-5)
    assert type(greedy) is bool


def test_boundary_fallback_and_truncation_audit():
    a=TinyAdapter(8)
    old=a.encode;a.encode=lambda text:[42] if text=='AB' else old(text)
    assert a.encode_pair('A','B')==([256,65],[66])
    assert a.audit['separate_boundary_fallback']==1
    a.score_tokens([256]+[65]*12,[66,67]);assert a.audit['left_truncated_requests']==1
    with pytest.raises(ValueError):a.score_tokens([256],[1]*9)


def test_rolling_matches_manual_token_score():
    a=TinyAdapter(4);seq=[256,*b'abcdef']
    expected=sum(a.score_tokens(seq[max(0,i-4):i],[seq[i]])[0] for i in range(1,len(seq)))
    assert a.rolling('abcdef')==pytest.approx(expected)
    assert a.rolling('')==0


def test_engine_benchmark_real_tiny_cpu():
    a=TinyAdapter(32)
    rows=run(a,warmup=1,repeat=2,lengths=(8,),budgets=(3,),texts={'sample':'abc'})
    assert len(rows)==2 and rows[0]['prompt_tokens']==8 and rows[1]['prompt_tokens']==4
    for row in rows:
        assert len(row['trials'])==2 and all(t['completion_tokens']==3 for t in row['trials'])
        assert row['statistics']['ttft_seconds']['p50']>0
        assert row['statistics']['peak_allocated_bytes'] is None


def test_frozen_samples_deterministic_and_content_sensitive():
    class Task:
        eval_docs=[{'question':str(i),'label':0} for i in range(130)]
        def __init__(self,name):self.name=name
        def get_config(self,k):return 'multiple_choice' if k=='output_type' else 'test' if k=='test_split' and self.has_test_docs() else 'val' if k=='validation_split' and not self.has_test_docs() else None
        def has_test_docs(self):return self.name=='arc_easy'
    tasks={k:Task(k) for k in TASKS};a=build_manifest(tasks);b=build_manifest(tasks)
    assert a==b and len(a['arc_easy']['records'])==100 and all(len(a[k]['records'])==20 for k in TASKS if k!='arc_easy')
    i=a['arc_easy']['records'][0]['index'];tasks['arc_easy'].eval_docs=[dict(x) for x in Task.eval_docs];tasks['arc_easy'].eval_docs[i]['label']=1
    assert build_manifest(tasks)['arc_easy']!=a['arc_easy']


def test_historical_evidence_checksums_and_metrics():
    h=historical_evidence()
    assert h['B09']['common_scored_documents']==3480 and h['B09']['own_bpb']==pytest.approx(.823391593299204)
    assert h['C09']['assistant_ppl']==pytest.approx(7.359134481466114)
    assert 'blind_review.csv' in b09_members()


def test_asset_sha_and_unknown_reference(tmp_path):
    p=tmp_path/'file';p.write_bytes(b'yes');assert asset(p,sha(p))['path']==str(p)
    with pytest.raises(ValueError,match='SHA256'):asset(p,'0'*64)
    with pytest.raises(ValueError,match='unavailable'):verify_entry({'models':{'reference_chat':{'status':'unavailable'}}},'reference_chat')


def test_chat_plain_and_native_rules_and_no_manual():
    a=SimpleNamespace(generate_text=lambda *args:'test')
    r=evaluate_adapter(a,'own_base','plain_text')
    assert r['metrics']['overall']['cases']==70 and r['metrics']['overall']['passed_cases']==0
    with pytest.raises(ValueError):evaluate_adapter(a,'own_sft','native_chat')
    a=SimpleNamespace(chat_turn=lambda m,b:{'messages':m,'response':''})
    r=evaluate_adapter(a,'reference_chat','native_chat')
    assert r['metrics']['overall']['turns']==120 and r['metrics']['diagnostics']['execution_status']['not_generated']==20


def test_report_partial_never_fake_complete(tmp_path):
    protocol={'protocol_id':PROTOCOL_ID,'shared_sha256':shared_hashes(),'source_sha256':source_hashes(),'diagnostic_protocol_sha256':sha(ROOT/'Experiment_Settings/evaluation_protocols/shared/verifiable_chat.json'),'tasks':{}}
    registry={'registry_id':'D_Lite_V_universal_models_v2','experiment_id':'exp001','profile_sha256':profile_sha('exp001'),'models':{m:{'status':'unavailable'} for m in ('own_base','own_sft','reference_base','reference_chat')}}
    p=tmp_path/'p.json';r=tmp_path/'r.json';write_new(p,protocol);write_new(r,registry)
    report=aggregate(p,r,[],tmp_path/'report')
    assert report['status']=='E_PARTIAL_EVIDENCE' and len(report['missing'])==12 and report['no_human_or_llm_judge']
    assert (tmp_path/'report/report.md').exists()
    with pytest.raises(FileExistsError):aggregate(p,r,[],tmp_path/'report')


def test_benchmark_preflight_rejects_late_overflow_before_any_trial(monkeypatch):
    import Evaluation.benchmark as benchmark
    adapter=SimpleNamespace(bos=0,context=16,encode=lambda text:list(text.encode()))
    calls=[]
    monkeypatch.setattr(benchmark,'trial',lambda *a: calls.append(a))
    with pytest.raises(ValueError,match=r'common_text/long, prompt=15, output=2, context=16'):
        benchmark.run(adapter,warmup=1,repeat=1,lengths=(4,),budgets=(1,2),texts={'short':'a','long':'x'*14})
    assert calls==[]


def test_benchmark_capacity_exact_boundary_and_shared_policy():
    from Evaluation.benchmark import prepare_cases,TEXTS
    adapter=SimpleNamespace(bos=0,context=16,encode=lambda text:list(text.encode()))
    cases=prepare_cases(adapter,lengths=(12,),budgets=(4,),texts={'edge':'x'*11})
    assert len(cases)==2 and all(len(ids)+b==16 for _,_,ids,b in cases)
    assert TEXTS['long'].count('The quick brown fox jumps over the lazy dog.')==9
