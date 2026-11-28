"""Thin integration against lm-eval 0.4.9.2; no task/scoring reimplementation."""
from lm_eval.api.model import LM


class HarnessAdapter(LM):
    def __init__(self,adapter):
        super().__init__();self.adapter=adapter
    @property
    def tokenizer_name(self): return type(self.adapter).__name__
    @property
    def device(self): return self.adapter.device
    @property
    def max_length(self): return self.adapter.context
    def loglikelihood(self,requests):
        return [self.adapter.loglikelihood(*r.args) for r in requests]
    def loglikelihood_rolling(self,requests):
        return [self.adapter.rolling(r.args[0]) for r in requests]
    def generate_until(self,requests):
        result=[]
        for request in requests:
            context,kw=request.args;kw=dict(kw)
            until=kw.pop('until',[]);until=[until] if isinstance(until,str) else until
            budget=kw.pop('max_gen_toks',64)
            if kw.pop('do_sample',False) or kw or not isinstance(until,list) or any(not isinstance(s,str) for s in until): raise ValueError('Unsupported generation kwargs; no silent approximation')
            result.append(self.adapter.generate_text(context,budget,until))
        return result
