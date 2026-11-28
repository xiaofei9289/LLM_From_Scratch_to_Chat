"""E06: aggregate machine-scored results, explicit partial status if inputs are missing."""
import argparse
from Evaluation.report import aggregate

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--protocol',required=True);p.add_argument('--registry',required=True);p.add_argument('--artifacts',nargs='*',default=[]);p.add_argument('--output-dir',required=True);a=p.parse_args()
    result=aggregate(a.protocol,a.registry,a.artifacts,a.output_dir);print(result['status'],result['missing'])
