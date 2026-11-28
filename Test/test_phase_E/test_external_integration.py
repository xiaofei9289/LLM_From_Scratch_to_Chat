"""Optional real dependency smoke. Skips explicitly if evaluation libraries are absent."""
from types import SimpleNamespace
import pytest
import torch


def test_actual_lm_eval_adapter_contract():
    pytest.importorskip('lm_eval')
    import importlib.metadata
    from Evaluation.protocol import HARNESS_VERSION
    assert importlib.metadata.version('lm_eval')==HARNESS_VERSION
    from lm_eval.api.model import LM
    from Evaluation.adapters.lm_eval_adapter import HarnessAdapter
    from Test.test_phase_E.test_evaluation_core import TinyAdapter
    a=TinyAdapter(32);h=HarnessAdapter(a)
    assert isinstance(h,LM) and h.rank==0 and h.world_size==1
    assert h.loglikelihood([SimpleNamespace(args=('A',' BC'))])==[a.loglikelihood('A',' BC')]
    assert h.loglikelihood_rolling([SimpleNamespace(args=('hello',))])[0]==pytest.approx(a.rolling('hello'))
    assert isinstance(h.generate_until([SimpleNamespace(args=('A',{'max_gen_toks':2,'until':['\n'],'do_sample':False}))])[0],str)
    with pytest.raises(ValueError):h.generate_until([SimpleNamespace(args=('A',{'do_sample':True}))])


def test_actual_transformers_cached_reference_stream():
    pytest.importorskip('transformers')
    import importlib.metadata
    assert importlib.metadata.version('transformers')=='4.57.1'
    from transformers import LlamaConfig,LlamaForCausalLM
    from Evaluation.adapters.minimind import MiniMindAdapter
    from Evaluation.adapters.base import ModelAdapter
    a=MiniMindAdapter.__new__(MiniMindAdapter);ModelAdapter.__init__(a)
    a.context=32;a.bos=1;a.eos=2;a.special={0,1,2}
    cfg=LlamaConfig(vocab_size=32,hidden_size=32,intermediate_size=64,num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=32,bos_token_id=1,eos_token_id=2,pad_token_id=0,tie_word_embeddings=True)
    a.model=LlamaForCausalLM(cfg).eval();ids=[1,5,6]
    stream=list(a.stream_ids(ids,4,stop=False))
    reference=[]
    with torch.inference_mode():
        for _ in range(4):
            logits=a.logits(torch.tensor([ids+reference]))[0,-1].float();logits[[0,1,2]]=-torch.inf;reference.append(int(logits.argmax().item()))
    assert stream==reference
