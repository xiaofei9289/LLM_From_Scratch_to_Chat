"""D-Lite-V: locked protocol, exact scores, missing turns and asset rejection."""
import json
from types import SimpleNamespace
import pytest
import torch
from Test.test_phase_C.test_phasec01_sft import ByteTokenizer, tiny_model
from Step05_inference_pipeline.inference00_config import InferenceConfig
from Step07_chat.chat01_engine import ChatEngine
from Workflows.Phase_D_Chat_Pipeline import workflow02_c09_d06_joint as joint
from Evaluation import scoring


def test_frozen_protocol_and_prompt_budget():
    policy,cases=joint.load_protocol()
    assert len(cases)==100 and policy['turns']==120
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
    case=next(c for c in cases if c['group']=='continuous')
    rows=list(scoring.score_case(case,{'turns':[{'response':''}]}))
    assert [r['execution_status'] for r in rows]==['empty_response','not_generated','not_generated']
    assert not any(r['passed'] for r in rows)


def test_automatic_rows_cover_all_planned_turns(tmp_path,monkeypatch):
    import sys
    from Step07_chat import chat01_engine
    policy,cases=joint.load_protocol()
    protocol=tmp_path/'protocol'; protocol.mkdir()
    (protocol/'prompts.jsonl').write_bytes((joint.PROTOCOL/'prompts.jsonl').read_bytes())
    ckpt=tmp_path/'mock.pt'; ckpt.write_bytes(b'mock-checkpoint')
    tok=tmp_path/'mock.json'; tok.write_bytes(b'mock-tokenizer')
    policy.update(checkpoint_sha256=joint.sha(ckpt),tokenizer_sha256=joint.sha(tok))
    (protocol/'protocol.json').write_text(json.dumps(policy))
    monkeypatch.setattr(joint,'PROTOCOL',protocol)
    from Evaluation import experiments
    original_profile=experiments.profile('exp001')
    original_profile['expected']['own_sft'].update(weights_sha256=joint.sha(ckpt),tokenizer_sha256=joint.sha(tok))
    monkeypatch.setattr(experiments,'profile',lambda eid='exp001':original_profile)
    class MockEngine:
        def __init__(self,cfg):
            self.config=cfg
            self.checkpoint_step=18262
            self.tokenizer=ByteTokenizer(); self.tokenizer.fingerprint=joint.sha(tok)
            self.model=tiny_model(265,512).eval()
        def chat(self,*a,**kw): return 'test'
        def stream(self,*a,**kw): yield 'test'
        def prepare_chat(self,*a,**kw): return None
        def stream_prepared(self,prepared,metadata):
            metadata.finish_reason='stop';metadata.completion_tokens=5;yield 'test'
    monkeypatch.setattr(chat01_engine,'ChatEngine',MockEngine)
    out=tmp_path/'out'
    monkeypatch.setattr(sys,'argv',['joint','--checkpoint',str(ckpt),'--tokenizer',str(tok),'--output-root',str(out),'--device','cpu'])
    joint.main()
    run=next(out.iterdir())
    report=json.loads((run/'report.json').read_text())
    assert report['status']=='C09_D06_INTERFACE_PASS_AUTOMATED_EVALUATION_COMPLETE' and report['completed_cases']==100
    rows=[json.loads(s) for s in (run/'automatic_scores.jsonl').read_text().splitlines()]
    assert len(rows)==120 and len({(r['case_id'],r['turn']) for r in rows})==120
    assert all(r['execution_status']=='generated' for r in rows)
    assert report['metrics']['overall']['passed_cases']==0 # deliberately bad model; completed != quality pass
    assert not (run/'human_review.csv').exists()
    assert len(json.loads((run/'chat_generation.json').read_text())['generations'])==100
    from Evaluation import chat
    imported=chat.verify_joint(run)
    assert imported['metrics']==report['metrics']
    changed=rows.copy();changed[0]=dict(changed[0],passed=True)
    (run/'automatic_scores.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in changed))
    with pytest.raises(ValueError,match='per-turn'):chat.verify_joint(run)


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
