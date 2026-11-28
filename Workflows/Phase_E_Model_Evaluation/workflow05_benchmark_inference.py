"""E05: engine only, fixed single GPU, forced output lengths. Run after backup is idle."""
import argparse
import platform
import torch
from Evaluation.protocol import verify,read,sha,write_new,versions
from Evaluation.model_registry import IDS,load_adapter,registry_experiment
from Evaluation.benchmark import run

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--protocol',required=True);p.add_argument('--registry',required=True);p.add_argument('--model-id',choices=IDS,required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--output',required=True);p.add_argument('--warmup',type=int,default=5);p.add_argument('--repeat',type=int,default=20);p.add_argument('--idle-confirmed',action='store_true');a=p.parse_args()
    if not a.idle_confirmed:p.error('Confirm exclusive GPU and no concurrent backup/other workload with --idle-confirmed')
    verify(a.protocol);registry=read(a.registry);adapter=load_adapter(registry,a.model_id,a.device);device=adapter.device
    environment={'versions':versions(),'python':platform.python_version(),'platform':platform.platform(),'device':str(device),'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None,'cuda':torch.version.cuda,'precision':'fp32_tf32_off','batch_size':1,'kv_cache':True}
    rows=run(adapter,a.warmup,a.repeat)
    formal=device.type=='cuda' and a.warmup==5 and a.repeat==20
    write_new(a.output,{'status':'ENGINE_BENCHMARK_COMPLETE' if formal else 'ENGINE_BENCHMARK_SMOKE_ONLY','experiment_id':registry_experiment(registry),'model_id':a.model_id,'model_identity':registry['models'][a.model_id],'registry_sha256':sha(a.registry),'protocol_sha256':sha(a.protocol),'device':str(device),'environment':environment,'warmup':a.warmup,'repeat':a.repeat,'rows':rows,'native_precision_note':'Native Nanochat FP32 parameters/activations; upstream BF16 rotary tables retained' if registry['models'][a.model_id].get('family')=='nanochat' else 'FP32 inference', 'note':'Time starts from prepared token IDs, TTFT first sampled token (not first visible text), EOS disabled to match fixed decode budget.'});print('E05',a.model_id,'formal' if formal else 'smoke')
