"""Single-device engine timing; forced fixed output lengths, no HTTP or queue."""
from contextlib import closing
import math
import statistics
import time
import torch

from .experiments import shared
_POLICY=shared('inference_benchmark')
TOKEN_LENGTHS=tuple(_POLICY['token_lengths'])
OUTPUT_LENGTHS=tuple(_POLICY['output_lengths'])
TEXTS=_POLICY['texts']


def sync(device):
    if device.type=='cuda': torch.cuda.synchronize(device)


def trial(adapter,ids,budget):
    if len(ids)+budget>adapter.context: raise ValueError('Benchmark context overflow')
    device=adapter.device;sync(device)
    if device.type=='cuda':
        baseline=torch.cuda.memory_allocated(device);torch.cuda.reset_peak_memory_stats(device)
    else: baseline=None
    start=time.perf_counter();first=None;count=0
    with closing(adapter.stream_ids(ids,budget,stop=False)) as stream:
        for _ in stream:
            count+=1
            if first is None:
                sync(device);first=time.perf_counter()
    sync(device);end=time.perf_counter()
    if count!=budget or first is None: raise RuntimeError('Fixed-output engine trial incomplete')
    decode=end-first
    return {'prompt_tokens':len(ids),'completion_tokens':count,'ttft_seconds':first-start,'total_seconds':end-start,'decode_tokens_per_second':(count-1)/decode if count>1 and decode>0 else None,
            'baseline_allocated_bytes':baseline,'peak_allocated_bytes':torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None,'peak_reserved_bytes':torch.cuda.max_memory_reserved(device) if device.type=='cuda' else None}


def summarize(trials):
    result={}
    for key in ('ttft_seconds','total_seconds','decode_tokens_per_second','peak_allocated_bytes','peak_reserved_bytes'):
        values=sorted(x[key] for x in trials if x[key] is not None)
        result[key]={'p50':statistics.median(values),'p95':values[math.ceil(.95*len(values))-1]} if values else None
    return result


def prepare_cases(adapter,lengths=TOKEN_LENGTHS,budgets=OUTPUT_LENGTHS,texts=TEXTS):
    """Encode and validate every case before any timed GPU work; never truncate."""
    budgets=tuple(budgets)
    if not budgets or any(type(b) is not int or b<1 for b in budgets): raise ValueError('Invalid output budget')
    prompts=[];seed=adapter.encode('The quick brown fox jumps over the lazy dog. ')
    if not seed: raise ValueError('Empty synthetic token seed')
    for n in lengths:
        if type(n) is not int or n<2: raise ValueError('Invalid prompt length')
        prompts.append(('token_length',str(n),[adapter.bos]+(seed*math.ceil((n-1)/len(seed)))[:n-1]))
    for name,text in texts.items(): prompts.append(('common_text',name,[adapter.bos,*adapter.encode(text)]))
    cases=[(kind,label,ids,budget) for kind,label,ids in prompts for budget in budgets]
    if not cases: raise ValueError('Empty benchmark cases')
    for kind,label,ids,budget in cases:
        if len(ids)+budget>adapter.context:
            raise ValueError(f'Benchmark context overflow: {kind}/{label}, prompt={len(ids)}, output={budget}, context={adapter.context}')
    return cases


def run(adapter,warmup=5,repeat=20,lengths=TOKEN_LENGTHS,budgets=OUTPUT_LENGTHS,texts=TEXTS):
    if type(warmup) is not int or type(repeat) is not int or warmup<0 or repeat<1: raise ValueError('Invalid repeat count')
    cases=prepare_cases(adapter,lengths,budgets,texts)
    rows=[]
    for kind,label,ids,budget in cases:
        for _ in range(warmup): trial(adapter,ids,budget)
        measured=[trial(adapter,ids,budget) for _ in range(repeat)]
        rows.append({'kind':kind,'label':label,'prompt_tokens':len(ids),'output_budget':budget,'trials':measured,'statistics':summarize(measured)})
    return rows
