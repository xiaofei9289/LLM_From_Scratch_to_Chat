from threading import Event
import pytest
from Step05_inference_pipeline import inference03_generator as gen
from Step07_chat.chat01_engine import GenerationMetadata
from Test.test_phase_D.test_phased01_chat import make_engine

M=[{'role':'user','content':'Q'}]

@pytest.mark.parametrize('tokens,expected,reason', [([260],'','stop'),([65,260],'A','stop'),([65,66,67,68],'ABCD','length'),(list('你'.encode())+[260],'你','stop')])
def test_exact_sample_metadata(monkeypatch,tokens,expected,reason):
    engine=make_engine(); seq=iter(tokens)
    monkeypatch.setattr(gen,'sample_next_tokens',lambda *a,**k:[next(seq)])
    p=engine.prepare_chat(M,max_new_tokens=4)
    m=GenerationMetadata()
    assert ''.join(engine.stream_prepared(p,m))==expected
    assert m.completion_tokens==len(tokens) and m.finish_reason==reason
    assert m.stop_token_sampled==(reason=='stop') and m.prompt_tokens==len(p.prompt_ids)
    assert m.generation_seconds>=0


def test_tiny_real_legacy_equivalence_and_trim():
    engine=make_engine(); messages=[{'role':'user','content':'X'*40},{'role':'assistant','content':'Y'},*M]
    p=engine.prepare_chat(messages,seed=99,greedy=False,top_k=3)
    m=GenerationMetadata(); opts=dict(seed=99,greedy=False,top_k=3)
    text=''.join(engine.stream_prepared(p,m))
    assert text==engine.chat(messages,**opts)==''.join(engine.stream(messages,**opts))
    assert p.dropped_turns==m.dropped_turns==1
    assert 1<=m.completion_tokens<=4


def test_cancel_before_prefill_and_between_steps(monkeypatch):
    engine=make_engine(); p=engine.prepare_chat(M); stop=Event();m=GenerationMetadata()
    stop.set()
    with pytest.raises(gen.GenerationCancelled): list(engine.stream_prepared(p,m,cancel_check=stop.is_set))
    assert m.finish_reason is None and m.completion_tokens==0
    stop.clear(); m=GenerationMetadata()
    monkeypatch.setattr(gen,'sample_next_tokens',lambda *a,**k:[65])
    g=engine.stream_prepared(p,m,cancel_check=stop.is_set)
    assert next(g)=='A'; stop.set()
    with pytest.raises(gen.GenerationCancelled): next(g)
    assert m.finish_reason is None and m.completion_tokens==1


def test_cancel_partial_utf8_no_flush(monkeypatch):
    engine=make_engine();p=engine.prepare_chat(M);stop=Event();m=GenerationMetadata()
    seq=iter([0xe4,0xbd]); calls=[]
    def sample(*a,**k):
        calls.append(1)
        if len(calls)==2: stop.set()
        return [next(seq)]
    monkeypatch.setattr(gen,'sample_next_tokens',sample)
    with pytest.raises(gen.GenerationCancelled): next(engine.stream_prepared(p,m,cancel_check=stop.is_set))
    assert m.finish_reason is None


def test_stage07_normal_tail_flush_and_metadata(monkeypatch):
    engine=make_engine(); p=engine.prepare_chat(M)
    seq=iter([0xe4,0xbd,260]); m=GenerationMetadata()
    monkeypatch.setattr(gen,'sample_next_tokens',lambda *a,**k:[next(seq)])
    assert list(engine.stream_prepared(p,m))==['�']
    assert m.completion_tokens==3 and m.finish_reason=='stop' and m.stop_token_sampled


def test_stage07_early_close_no_finish(monkeypatch):
    engine=make_engine(); p=engine.prepare_chat(M); m=GenerationMetadata()
    monkeypatch.setattr(gen,'sample_next_tokens',lambda *a,**k:[65])
    from contextlib import closing
    with closing(engine.stream_prepared(p,m)) as stream:
        assert next(stream)=='A'
    assert m.finish_reason is None and m.completion_tokens==1
    assert m.generation_seconds>=0
