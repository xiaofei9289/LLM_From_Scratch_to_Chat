"""Summarize two or three completed/partial E06 reports without mixing protocols."""
import argparse
from Evaluation.cross_report import cross_report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reports',nargs='+',required=True,help='E06 report directories');p.add_argument('--output-dir',required=True);a=p.parse_args();r=cross_report(a.reports,a.output_dir);print(r['status'],r['comparability'])
