"""E04: automatic native chat comparison and controlled Base/SFT plain-text diagnostics."""
import argparse
from Evaluation.protocol import read,sha,write_new
from Evaluation.model_registry import load_adapter
from Evaluation.model_registry import registry_experiment
from Evaluation.chat import verify_joint,evaluate_adapter

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registry',required=True);p.add_argument('--model-id',choices=('own_base','own_sft','reference_chat'),required=True);p.add_argument('--mode',choices=('native_chat','plain_text'),required=True);p.add_argument('--joint-run');p.add_argument('--device',default='cuda:0');p.add_argument('--output',required=True);a=p.parse_args()
    registry=read(a.registry)
    if a.model_id=='own_sft' and a.mode=='native_chat':
        if not a.joint_run:p.error('Reuse --joint-run; do not rerun own native generation')
        obj=verify_joint(a.joint_run,registry,a.registry)
    else:
        if a.joint_run:p.error('--joint-run only for own_sft native_chat')
        obj=evaluate_adapter(load_adapter(registry,a.model_id,a.device),a.model_id,a.mode)
    obj.update(experiment_id=registry_experiment(registry),model_identity=registry['models'][a.model_id],registry_sha256=sha(a.registry));write_new(a.output,obj);print('E04_CHAT_AUTOMATED_EVALUATION_COMPLETE',a.model_id,a.mode)
