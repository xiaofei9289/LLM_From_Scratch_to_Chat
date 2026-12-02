"""E02: bind local model files; optional real loading smoke, no downloading remote code."""
import argparse
from Evaluation.model_registry import build_registry,build_registry_from_manifest,load_adapter
from Evaluation.protocol import write_new

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('base','sft','tokenizer','reference-base','reference-tokenizer','reference-config'):p.add_argument('--'+k)
    for k in ('chat','chat-sha','chat-revision','chat-template','chat-template-sha'):p.add_argument('--'+k)
    p.add_argument('--experiment',choices=('exp001','exp002','exp003'),default='exp001');p.add_argument('--assets',help='Reviewed asset manifest for new checkpoints');p.add_argument('--output',required=True);p.add_argument('--smoke-device');a=p.parse_args();args=vars(a).copy();out=args.pop('output');device=args.pop('smoke_device')
    eid=args.pop('experiment');manifest=args.pop('assets')
    if manifest:
        if any(value is not None for value in args.values()):
            p.error('Use either --assets or the frozen historical asset flags')
        registry = build_registry_from_manifest(eid, manifest)
    else:
        if eid != 'exp001' or not all(args[key] for key in ('base','sft','tokenizer','reference_base','reference_tokenizer','reference_config')):
            p.error('Provide --assets for the selected experiment')
        registry = build_registry(**args)
    if device:
        import gc,torch
        smoke={}
        for mid,r in registry['models'].items():
            if r.get('status')=='unavailable':continue
            adapter=load_adapter(registry,mid,device);score=adapter.loglikelihood('Question: 1+1? Answer:',' 2');smoke[mid]={'finite_score':score[0],'greedy':score[1]}
            if mid=='reference_chat' and eid=='exp001':
                messages=[{'role':'system','content':'You are a helpful assistant.'},{'role':'user','content':'中国的首都是哪里？'}]
                turn=adapter.chat_turn(messages,4);meta=turn['metadata']
                if not isinstance(turn['response'],str) or not 0<meta['prompt_tokens']<=adapter.context-4 or not 1<=meta['completion_tokens']<=4 or meta['finish_reason'] not in ('stop','length'):
                    raise ValueError('Reference native chat smoke failed')
                smoke[mid]['native_chat_smoke']={'passed':True,'prompt_tokens':meta['prompt_tokens'],'completion_tokens':meta['completion_tokens'],'finish_reason':meta['finish_reason']}
            del adapter;gc.collect()
            if torch.cuda.is_available():torch.cuda.empty_cache()
        registry['loading_smoke']=smoke
    write_new(out,registry);print('E02_REGISTRY_FROZEN',list(registry['models']))
