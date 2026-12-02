"""CPU Chat acceptance; reuse Phase C's synthetic byte tokenizer and real tiny GPT."""
from copy import deepcopy
from contextlib import closing
from dataclasses import replace
import sys
import pytest
import torch
from Test.test_phase_C.test_phasec01_sft import ByteTokenizer, tiny_model
from Step05_inference_pipeline.inference00_config import InferenceConfig
from Step06_post_training.post02_chat_template import render_conversation
from Step07_chat.chat01_engine import ChatEngine
from Step07_chat.chat03_evaluate import evaluate_case
from Step07_chat.chat04_context import prepare_chat_context
from Step07_chat import chat01_engine, chat02_cli


def msg(role, content):
    return {"role": role, "content": content}


def render(messages):
    return render_conversation(ByteTokenizer(), messages, for_generation=True)[0]


def make_engine():
    engine = ChatEngine.__new__(ChatEngine)
    engine.config = InferenceConfig(device="cpu", greedy=True, max_new_tokens=4, top_k=5, seed=42)
    torch.manual_seed(7)
    engine.model = tiny_model(265, 32).eval()
    engine.tokenizer = ByteTokenizer()
    return engine


def test_context_exact_fit():
    messages = [msg("system", "S"), msg("user", "你好")]
    expected = render(messages)
    assert prepare_chat_context(ByteTokenizer(), messages, len(expected)+4, 4) == (expected, 0)


def test_trim_preserves_system_and_order():
    messages = [msg("system", "规则"), msg("user", "old"), msg("assistant", "A"*20),
                msg("user", "new"), msg("assistant", "B"), msg("user", "Q")]
    original = deepcopy(messages)
    expected = render([messages[0], *messages[3:]])
    assert prepare_chat_context(ByteTokenizer(), messages, len(expected)+4, 4) == (expected, 1)
    expected = render([messages[0], messages[-1]])
    assert prepare_chat_context(ByteTokenizer(), messages, len(expected)+4, 4) == (expected, 2)
    assert messages == original


def test_trim_without_system_and_strict_rejection():
    messages = [msg("user", "old"), msg("assistant", "A"*20), msg("user", "Q")]
    assert prepare_chat_context(ByteTokenizer(), messages, 12, 4) == (render(messages[-1:]), 1)
    with pytest.raises(ValueError, match="exceeds context"):
        prepare_chat_context(ByteTokenizer(), messages, 12, 4, trim_history=False)


@pytest.mark.parametrize("messages", [[msg("system", "S"), msg("user", "Q"*100)], [msg("user", "Q"*100)]])
def test_current_input_never_truncated(messages):
    with pytest.raises(ValueError, match="exceeds context"):
        prepare_chat_context(ByteTokenizer(), messages, 32, 4)


def test_invalid_history_not_hidden():
    messages = [msg("user", "Q"*100), msg("assistant", " "), msg("user", "Q")]
    with pytest.raises(ValueError, match="nonempty"):
        prepare_chat_context(ByteTokenizer(), messages, 32, 4)


def test_request_overrides_do_not_mutate_config(monkeypatch):
    engine = make_engine(); original = replace(engine.config)
    captured = []
    def generate(model, ids, **options):
        captured.append(options)
        yield 65
    monkeypatch.setattr(chat01_engine, "stream_token_ids", generate)
    assert engine.chat([msg("user", "Q")], greedy=False, temperature=.5, top_k=None, seed=None, max_new_tokens=7) == "A"
    opts = captured[-1]
    assert (opts["greedy"], opts["temperature"], opts["top_k"], opts["seed"], opts["max_new_tokens"]) == (False, .5, None, None, 7)
    assert engine.config == original
    default = engine.prepare_chat([msg("user", "Q")]).options
    assert (default["top_k"], default["seed"], default["greedy"]) == (5, 42, True)
    assert default["eos_token_id"] not in default["forbidden_token_ids"]


@pytest.mark.parametrize("kwargs", [{"temperature": float("nan")}, {"temperature":0}, {"top_k":0}, {"top_k":1.5}, {"seed":True}, {"seed":2**64}, {"greedy":"yes"}, {"max_new_tokens":0}])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        make_engine().prepare_chat([msg("user", "Q")], **kwargs)


def test_real_gpt_stream_matches_chat_after_trim():
    engine = make_engine()
    messages = [msg("system", "S"), msg("user", "old"), msg("assistant", "A"*40), msg("user", "Q")]
    ids = list(engine.prepare_chat(messages).prompt_ids)
    assert ids == render([messages[0], messages[-1]])
    for greedy in (True, False):
        options = dict(greedy=greedy, seed=9, top_k=3)
        assert engine.chat(messages, **options) == "".join(engine.stream(messages, **options))


def test_stream_utf8_and_early_close(monkeypatch):
    engine = make_engine(); closed=[]
    def tokens(*args, **kwargs):
        try:
            yield from "你好".encode()
        finally:
            closed.append(True)
    monkeypatch.setattr(chat01_engine, "stream_token_ids", tokens)
    assert "".join(engine.stream([msg("user", "Q")])) == "你好"
    with closing(engine.stream([msg("user", "Q")])) as stream:
        assert next(stream) == "你"
    assert closed == [True, True]


def test_fixed_and_continuous_evaluation():
    calls=[]
    class Engine:
        def chat(self, messages, **kwargs):
            calls.append((deepcopy(messages), kwargs)); return f"A{len(calls)}"
    engine = Engine(); fixed=[msg("user", "Q")]
    assert evaluate_case(engine, {"messages":fixed}) == {"messages":fixed,"response":"A1"}
    assert calls[0][1] == {"trim_history":False}
    result=evaluate_case(engine, {"system":"S", "user_turns":["Q1","Q2"]})
    assert result["status"] == "completed"
    assert calls[-1][0] == [msg("system","S"), msg("user","Q1"), msg("assistant","A2"), msg("user","Q2")]
    assert result["turns"][-1]["response"] == "A3"


def test_empty_response_stops_continuous_case():
    class Engine:
        def chat(self, messages): return " "
    result = evaluate_case(Engine(), {"user_turns":["Q1","Q2"]})
    assert result["status"] == "empty_response" and len(result["turns"]) == 1


def test_invalid_case_fails_before_generation():
    with pytest.raises(ValueError):
        evaluate_case(None, {"user_turns":["Q", ""]})
    with pytest.raises(ValueError):
        evaluate_case(None, {"messages":[], "user_turns":["Q"]})


def test_cli_reset_preserves_system_and_rejects_failed_turn(monkeypatch):
    calls=[]; configs=[]
    class Engine:
        def __init__(self, cfg): configs.append(cfg)
        def stream(self, messages):
            calls.append(deepcopy(messages))
            if messages[-1]["content"] == "bad":
                raise ValueError("too long")
            yield "A"
    inputs=iter(["Q1", "bad", "Q2", "/reset", "Q3", "/quit"])
    monkeypatch.setattr(chat02_cli, "ChatEngine", Engine)
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    monkeypatch.setattr(sys, "argv", ["cli", "--checkpoint", "x", "--tokenizer", "y", "--system", "S", "--temperature", ".5", "--top-k", "3", "--random-seed"])
    chat02_cli.main()
    assert (configs[0].temperature, configs[0].top_k, configs[0].seed) == (.5, 3, None)
    assert calls[2] == [msg("system","S"),msg("user","Q1"),msg("assistant","A"),msg("user","Q2")]
    assert calls[3] == [msg("system","S"),msg("user","Q3")]


@pytest.mark.parametrize('context,trim', [(0,True), (True,True), (32.5,True), (32,'false'), (32,1)])
def test_stage07_context_contract(context, trim):
    with pytest.raises(ValueError):
        prepare_chat_context(ByteTokenizer(), [msg('user','Q')], context, 4, trim_history=trim)


class CountingCacheTokenizer(ByteTokenizer):
    def __init__(self):
        self.singles = []

    def encode_batch(self, *args, **kwargs):
        pytest.fail('online chat must not call batch encoding')

    def encode_ordinary(self, text):
        self.singles.append(text)
        return super().encode_ordinary(text)


@pytest.mark.parametrize('system', [False, True])
@pytest.mark.parametrize('drop', [0, 1, 4])
def test_stage07_cache_exact(system, drop):
    prefix = [msg('system','规则')] if system else []
    turns = [m for i in range(4) for m in (msg('user',f'U{i} <|bos|>'),msg('assistant','回答'))]
    rows = prefix + turns + [msg('user','Q🙂')]
    expected = render(prefix + turns[2*drop:] + rows[-1:])
    tok = CountingCacheTokenizer(); original = deepcopy(rows)
    assert prepare_chat_context(tok, rows, len(expected)+4, 4) == (expected, drop)
    first = list(tok.singles)
    assert len(first) == len(set(first)) == 6 + (drop if system else 0)
    assert prepare_chat_context(tok, rows, len(expected)+4, 4) == (expected, drop)
    assert tok.singles == first + first
    assert rows == original


@pytest.mark.parametrize('trim', [False, True])
def test_stage07_no_batch_for_valid_chat(trim):
    tok = CountingCacheTokenizer()
    rows = [msg('user','Q')]
    assert prepare_chat_context(tok, rows, 32, 4, trim_history=trim) == (render(rows),0)
    assert tok.singles == ['Q']


def test_stage07_invalid_history_before_encoding():
    tok = CountingCacheTokenizer()
    with pytest.raises(ValueError):
        prepare_chat_context(tok, [msg('user','Q'), msg('assistant',' '), msg('user','Q')],32,4)
    assert tok.singles == []


def test_stage07_legacy_cache():
    class Legacy(ByteTokenizer):
        def __init__(self): self.calls = []
        def encode_ordinary(self, text):
            self.calls.append(text)
            return super().encode_ordinary(text)
    tok = Legacy()
    rows = [msg('user','old'),msg('assistant','answer')]*20 + [msg('user','Q')]
    expected = render(rows[-1:])
    assert prepare_chat_context(tok,rows,len(expected)+4,4) == (expected,20)
    assert tok.calls == ['old','answer','Q']


def test_stage07_native_tiktoken_cache(monkeypatch):
    pytest.importorskip('tiktoken')
    from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
    from Step01_tokenizer.tokenizer01_bpe_core import SPECIAL_TOKENS
    vocab = {i:bytes([i]) for i in range(256)}
    special = {s:256+i for i,s in enumerate(SPECIAL_TOKENS)}
    vocab.update({i:s.encode() for s,i in special.items()})
    tok = ByteLevelBPETokenizer(vocab, special)
    rows = [msg('system','规则'),msg('user','old <|bos|>'),msg('assistant','🙂'),msg('user','你好')]
    expected = render_conversation(tok,[rows[0],rows[-1]],for_generation=True)[0]
    calls = []; ordinary = tok.encode_ordinary
    def spy(text):
        calls.append(text); return ordinary(text)
    def forbidden(*args, **kwargs):
        pytest.fail('online chat must not call batch encoding')
    monkeypatch.setattr(tok, 'encode_ordinary', spy)
    monkeypatch.setattr(type(tok.encoding), 'encode_ordinary_batch', forbidden)
    assert prepare_chat_context(tok,rows,len(expected)+4,4) == (expected,1)
    assert len(calls) == len(set(calls)) == 4
    assert expected.count(special['<|bos|>'])==1


@pytest.mark.parametrize('payload,expected', [(b'',[]),(b'A\xe4\xbd',['A','�']),('你🙂'.encode(),['你','🙂']),(b'\xffA',['�','A'])])
def test_stage07_iterdecode_chunks(monkeypatch,payload,expected):
    engine=make_engine(); closed=[]
    def tokens(*args,**kwargs):
        try: yield from payload
        finally: closed.append(True)
    monkeypatch.setattr(chat01_engine,'stream_token_ids',tokens)
    assert list(engine.stream([msg('user','Q')])) == expected
    assert closed==[True]


@pytest.mark.parametrize('flag,value', [('--max-new-tokens','0'),('--temperature','nan'),('--top-k','0'),('--seed',str(2**64))])
def test_stage07_cli_preflight(monkeypatch,flag,value):
    monkeypatch.setattr(chat02_cli,'ChatEngine',lambda *_:pytest.fail('model loaded'))
    monkeypatch.setattr(sys,'argv',['cli','--checkpoint','x','--tokenizer','y',flag,value])
    with pytest.raises(SystemExit) as exc: chat02_cli.main()
    assert exc.value.code==2


@pytest.mark.parametrize('case',[None,[],1,{'messages':[]},{'messages':[msg('assistant','A')]}])
def test_stage07_invalid_eval_case(case):
    with pytest.raises(ValueError): evaluate_case(None,case)


@pytest.mark.parametrize('mode',['normal','checkpoint_loading','checkpoint_generation','tokenizer_loading','tokenizer_generation','prompts_replaced','existing_output','bad_case','empty','bad_budget'])
def test_stage07_evaluation_identity(monkeypatch,tmp_path,mode):
    import hashlib,json
    from types import SimpleNamespace
    from Step07_chat import chat03_evaluate as module
    ck,tok,prompts,out = [tmp_path/n for n in ('ck','tok','prompts','out')]
    ck.write_bytes(b'checkpoint'); tok.write_bytes(b'tokenizer')
    rows = {'messages':[msg('user','Q\u2028🙂')]}
    raw = (json.dumps(rows,ensure_ascii=False)+'\r\n').encode()
    if mode=='bad_case': raw=b'[]\n'
    if mode=='empty': raw=b'\n'
    prompts.write_bytes(raw)
    sha=lambda b:hashlib.sha256(b).hexdigest()
    calls=[]
    class Engine:
        def __init__(self,config):
            calls.append('load')
            if mode=='checkpoint_loading': ck.write_bytes(b'changed')
            if mode=='tokenizer_loading': tok.write_bytes(b'changed')
            if mode=='prompts_replaced': prompts.write_text('{"user_turns":["different"]}\n')
            self.tokenizer=SimpleNamespace(fingerprint=sha(tok.read_bytes()))
            self.checkpoint_step=3
        def chat(self,messages,**kwargs):
            if mode=='checkpoint_generation': ck.write_bytes(b'changed')
            if mode=='tokenizer_generation': tok.write_bytes(b'changed')
            calls.append(messages); return 'A'
    monkeypatch.setattr(module,'ChatEngine',Engine)
    monkeypatch.setattr(sys,'argv',['eval','--checkpoint',str(ck),'--tokenizer',str(tok),'--prompts',str(prompts),'--output',str(out),'--max-new-tokens','0' if mode=='bad_budget' else '4'])
    if mode=='existing_output': out.write_bytes(b'keep')
    if mode in ('normal','prompts_replaced'):
        module.main(); result=json.loads(out.read_text())
        assert result['prompts_sha256']==sha(raw)
        assert result['checkpoint_sha256']==sha(b'checkpoint')
        assert result['tokenizer_sha256']==sha(b'tokenizer')
        assert result['generations']==[{'messages':rows['messages'],'response':'A'}]
    else:
        with pytest.raises((ValueError,FileExistsError)): module.main()
        if mode=='existing_output': assert out.read_bytes()==b'keep'
        else: assert not out.exists()
        if mode in ('existing_output','bad_case','empty','bad_budget'): assert calls==[]
