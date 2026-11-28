"""C09/D06 protocol tests; no official weights or network needed."""
import json
from types import SimpleNamespace
import pytest
import torch
from Test.test_phase_C.test_phasec01_sft import ByteTokenizer, tiny_model
from Step05_inference_pipeline.inference00_config import InferenceConfig
from Step07_chat.chat01_engine import ChatEngine
from Step07_chat.chat03_evaluate import evaluate_case
from Workflows.Phase_D_Chat_Pipeline import workflow02_c09_d06_joint as joint


def test_frozen_protocol_and_prompt_budget():
    policy,cases=joint.load_protocol()
    assert len(cases)==24 and policy['turns']==29
    engine=SimpleNamespace(tokenizer=ByteTokenizer(),model=SimpleNamespace(config=SimpleNamespace(context_length=512)))
    joint.preflight(engine,cases,64)


def test_modified_prompts_rejected(tmp_path,monkeypatch):
    for name in ('protocol.json','prompts.jsonl'):
        (tmp_path/name).write_bytes((joint.PROTOCOL/name).read_bytes())
    with (tmp_path/'prompts.jsonl').open('a') as f: f.write('\n')
    monkeypatch.setattr(joint,'PROTOCOL',tmp_path)
    with pytest.raises(ValueError,match='SHA256'): joint.load_protocol()


def test_empty_continuous_response_records_unattempted_turns():
    _,cases=joint.load_protocol()
    case=next(c for c in cases if c['id']=='M02')
    engine=SimpleNamespace(chat=lambda *a,**kw:'')
    rows=list(joint.review_rows(case,evaluate_case(engine,case)))
    assert [r['execution_status'] for r in rows]==['empty_response','not_generated','not_generated']
    assert all(r['task_score_0_1_2']=='' for r in rows)


def test_review_rows_cover_all_planned_turns(tmp_path,monkeypatch):
    import csv, sys
    from Step07_chat import chat01_engine
    policy,cases=joint.load_protocol()
    protocol=tmp_path/'protocol'; protocol.mkdir()
    (protocol/'prompts.jsonl').write_bytes((joint.PROTOCOL/'prompts.jsonl').read_bytes())
    ckpt=tmp_path/'mock.pt'; ckpt.write_bytes(b'mock-checkpoint')
    tok=tmp_path/'mock.json'; tok.write_bytes(b'mock-tokenizer')
    policy.update(checkpoint_sha256=joint.sha(ckpt),tokenizer_sha256=joint.sha(tok))
    (protocol/'protocol.json').write_text(json.dumps(policy))
    monkeypatch.setattr(joint,'PROTOCOL',protocol)
    class MockEngine:
        def __init__(self,cfg):
            self.config=cfg
            self.checkpoint_step=18262
            self.tokenizer=ByteTokenizer(); self.tokenizer.fingerprint=joint.sha(tok)
            self.model=tiny_model(265,512).eval()
        def chat(self,*a,**kw): return 'test'
        def stream(self,*a,**kw): yield 'test'
    monkeypatch.setattr(chat01_engine,'ChatEngine',MockEngine)
    out=tmp_path/'out'
    monkeypatch.setattr(sys,'argv',['joint','--checkpoint',str(ckpt),'--tokenizer',str(tok),'--output-root',str(out),'--device','cpu'])
    joint.main()
    run=next(out.iterdir())
    report=json.loads((run/'report.json').read_text())
    assert report['status']=='C09_D06_INTERFACE_PASS_QUALITY_REVIEW_PENDING' and report['completed_cases']==24
    assert report['empty_turns']==0 and report['quality_review']=='pending'
    with (run/'human_review.csv').open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    assert len(rows)==29 and len({(r['case_id'],r['turn']) for r in rows})==29
    assert all(r['execution_status']=='generated' and r['task_score_0_1_2']=='' for r in rows)
    assert len(json.loads((run/'chat_generation.json').read_text())['generations'])==24


def test_real_tiny_interface_checks():
    engine=ChatEngine.__new__(ChatEngine)
    engine.config=InferenceConfig(device='cpu',greedy=True,max_new_tokens=8)
    engine.tokenizer=ByteTokenizer()
    torch.manual_seed(7)
    engine.model=tiny_model(265,128).eval()
    r=joint.interface_checks(engine)
    assert r['passed'] and all(r['checks'].values())


def test_asset_mismatch_fail_closed(tmp_path,monkeypatch):
    import sys
    p=tmp_path/'bad.pt'; p.write_bytes(b'bad')
    t=tmp_path/'bad.json'; t.write_bytes(b'bad')
    out=tmp_path/'out'
    monkeypatch.setattr(sys,'argv',['joint','--checkpoint',str(p),'--tokenizer',str(t),'--output-root',str(out),'--device','cpu'])
    with pytest.raises(ValueError,match='identity mismatch'): joint.main()
    report=json.loads(next(out.glob('*/report.json')).read_text())
    assert report['status']=='FAILED' and report['completed_cases']==0
