"""E01: download/inspect real task data via lm-eval and freeze IDs before model runs."""
import argparse
from Evaluation.protocol import freeze

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);a=p.parse_args()
    obj=freeze(a.output);print('E01_PROTOCOL_FROZEN', {k:len(v['records']) for k,v in obj['tasks'].items()})
