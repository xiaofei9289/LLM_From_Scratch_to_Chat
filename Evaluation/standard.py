"""E03 standard tasks through pinned lm-evaluation-harness."""
from .protocol import verify,sha,write_new,versions,SEED
from .model_registry import load_adapter,registry_experiment


def evaluate(protocol_path,registry_path,registry,model_id,device,output):
    protocol,tasks=verify(protocol_path)
    adapter=load_adapter(registry,model_id,device)
    if adapter.context<protocol["context"]: raise ValueError("Model context below shared scoring limit")
    adapter.context=protocol["context"]  # common scoring cap only; no model config mutation
    from .adapters.lm_eval_adapter import HarnessAdapter
    import lm_eval
    samples={name:[r['index'] for r in task['records']] for name,task in protocol['tasks'].items()}
    result=lm_eval.simple_evaluate(model=HarnessAdapter(adapter),tasks=list(tasks.values()),samples=samples,num_fewshot=0,batch_size=1,
                                   random_seed=SEED,numpy_random_seed=SEED,torch_random_seed=SEED,fewshot_random_seed=SEED,
                                   log_samples=True,bootstrap_iters=0,apply_chat_template=False)
    if set(result['samples'])!=set(samples): raise ValueError('Harness task result mismatch')
    # v0.4.9.2 sample doc_id may be reindexed; check actual selected document content/order.
    from .protocol import digest
    for name,records in protocol['tasks'].items():
        actual=[digest(x['doc']) for x in result['samples'][name]]
        expected=[r['doc_sha256'] for r in records['records']]
        if actual!=expected: raise ValueError(f'Harness selected sample mismatch: {name}')
    # Normalize library scalar/metadata values via library's own JSON encoder helper.
    import json
    from lm_eval.utils import handle_non_serializable
    clean=json.loads(json.dumps(result,default=handle_non_serializable))
    obj={'status':'STANDARD_SUBSET_EVALUATION_COMPLETE','experiment_id':registry_experiment(registry),'model_id':model_id,'model_identity':registry['models'][model_id],'protocol_sha256':sha(protocol_path),'registry_sha256':sha(registry_path),'versions':versions(),'device':str(adapter.device),'audit':dict(adapter.audit),'native_precision_note':'Native Nanochat FP32 parameters/activations; upstream BF16 rotary tables retained' if registry['models'][model_id].get('family')=='nanochat' else 'FP32 inference','results':clean}
    write_new(output,obj);return obj
