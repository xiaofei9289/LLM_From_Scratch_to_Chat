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
        captured.append(options); return ids+[65], [65]
    monkeypatch.setattr(chat01_engine, "generate_token_ids", generate)
    assert engine.chat([msg("user", "Q")], greedy=False, temperature=.5, top_k=None, seed=None, max_new_tokens=7) == "A"
    opts = captured[-1]
    assert (opts["greedy"], opts["temperature"], opts["top_k"], opts["seed"], opts["max_new_tokens"]) == (False, .5, None, None, 7)
    assert engine.config == original
    _, default = engine._prepare([msg("user", "Q")])
    assert (default["top_k"], default["seed"], default["greedy"]) == (5, 42, True)
    assert default["eos_token_id"] not in default["forbidden_token_ids"]


@pytest.mark.parametrize("kwargs", [{"temperature": float("nan")}, {"temperature":0}, {"top_k":0}, {"top_k":1.5}, {"seed":True}, {"seed":2**64}, {"greedy":"yes"}, {"max_new_tokens":0}])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        make_engine()._prepare([msg("user", "Q")], **kwargs)


def test_real_gpt_stream_matches_chat_after_trim():
    engine = make_engine()
    messages = [msg("system", "S"), msg("user", "old"), msg("assistant", "A"*40), msg("user", "Q")]
    ids, _ = engine._prepare(messages)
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
