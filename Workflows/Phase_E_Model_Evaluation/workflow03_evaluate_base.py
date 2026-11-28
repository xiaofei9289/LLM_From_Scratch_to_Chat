"""E03: standard MCQ on each of the four models, identical plain-text conditions."""
import argparse
from Evaluation.standard import evaluate
from Evaluation.protocol import read
from Evaluation.model_registry import IDS

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--protocol',required=True);p.add_argument('--registry',required=True);p.add_argument('--model-id',choices=IDS,required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--output',required=True);a=p.parse_args()
    evaluate(a.protocol,a.registry,read(a.registry),a.model_id,a.device,a.output);print('E03_STANDARD_SUBSET_EVALUATION_COMPLETE',a.model_id)
