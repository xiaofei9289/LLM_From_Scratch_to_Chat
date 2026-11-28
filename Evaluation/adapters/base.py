"""Common token-level scoring with explicit boundary/truncation audit."""
from collections import Counter
import math
import torch


class ModelAdapter:
    context: int  # actual native context is set by each adapter
    def __init__(self): self.audit=Counter()
    @property
    def device(self): return next(self.model.parameters()).device

    def encode_pair(self,context,continuation):
        # Move trailing context spaces into the target, matching harness convention.
        trimmed=context.rstrip();continuation=context[len(trimmed):]+continuation;context=trimmed
        prefix=self.encode(context);whole=self.encode(context+continuation)
        if whole[:len(prefix)]==prefix and len(whole)>len(prefix):
            target=whole[len(prefix):]
        else:
            target=self.encode(continuation)
            self.audit['separate_boundary_fallback']+=1
        if not target: raise ValueError('Empty continuation tokenization')
        self.audit['likelihood_requests']+=1
        return [self.bos,*prefix],target

    @torch.inference_mode()
    def score_tokens(self,context,target):
        if not context or not target or len(target)>self.context: raise ValueError('Invalid token scoring request')
        # Input excludes last target; every target has exactly one predicting position.
        max_prefix=self.context-len(target)+1
        if len(context)>max_prefix:
            self.audit['left_truncated_requests']+=1
            context=context[-max_prefix:]
        ids=torch.tensor([context+target[:-1]],dtype=torch.long,device=self.device)
        logits=self.logits(ids)[0,len(context)-1:len(context)-1+len(target)].float()
        y=torch.tensor(target,dtype=torch.long,device=self.device)
        lp=logits.log_softmax(-1).gather(1,y[:,None]).sum().item()
        if not math.isfinite(lp): raise ValueError('Nonfinite conditional loglikelihood')
        return float(lp),bool(torch.equal(logits.argmax(-1),y))

    def loglikelihood(self,context,continuation):
        return self.score_tokens(*self.encode_pair(context,continuation))

    def rolling(self,text):
        # Maximal left context per token; deliberately simple reference path, not in mandatory MCQ.
        ids=self.encode(text);seq=[self.bos,*ids]
        return sum(self.score_tokens(seq[max(0,i-self.context):i],[seq[i]])[0] for i in range(1,len(seq)))

    def generate_text(self,context,budget,until=()):
        if type(budget) is not int or not 0<budget<self.context: raise ValueError('Invalid generation budget')
        ids=[self.bos,*self.encode(context)]
        if len(ids)+budget>self.context:
            self.audit['generation_context_truncated']+=1;ids=ids[-(self.context-budget):]
        tokens=[]
        for token in self.stream_ids(ids,budget,stop=True):
            if token==self.eos: break
            tokens.append(token)
            text=self.decode(tokens)
            hits=[text.index(s) for s in until if s and s in text]
            if hits:return text[:min(hits)]
        return self.decode(tokens)
