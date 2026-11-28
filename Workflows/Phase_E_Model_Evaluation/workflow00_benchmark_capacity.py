"""Real four-model context preflight, no timing or training."""
import argparse
import gc
import torch
from Evaluation.benchmark import prepare_cases
from Evaluation.model_registry import load_adapter, IDS
from Evaluation.protocol import read, sha, write_new
from Evaluation.experiments import shared_hashes

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--registry',required=True);p.add_argument('--output',required=True);p.add_argument('--device',default='cuda:0');a=p.parse_args()
    registry=read(a.registry); rows={}
    for mid in IDS:
        if registry['models'][mid].get('status')=='unavailable':raise ValueError('Full registry required: '+mid)
        adapter=load_adapter(registry,mid,a.device)
        rows[mid]=[{'kind':k,'label':l,'prompt_tokens':len(ids),'output_budget':b,'context':adapter.context} for k,l,ids,b in prepare_cases(adapter)]
        print(mid,rows[mid],flush=True)
        del adapter;gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
    write_new(a.output,{'status':'BENCHMARK_ALL_MODEL_CAPACITY_PASS','registry_sha256':sha(a.registry),'shared_sha256':shared_hashes(),'models':rows})
    print('BENCHMARK_ALL_MODEL_CAPACITY_PASS')
