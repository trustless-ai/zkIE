#!/usr/bin/env python3
"""Small static report charts from published aggregate CSVs."""
import argparse,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);a=p.parse_args()
    rows=list(csv.DictReader((a.results/'metric-summary.csv').open()))
    fig,axes=plt.subplots(1,3,figsize=(12,3.6))
    for population in ['historical9','base300','paired72']:
        r=sorted([x for x in rows if x['population']==population and x['reference']=='fp32'],key=lambda x:int(x['prob_bits']))
        for ax,key,title in zip(axes,['mae_case_mean','centered_rmse_case_mean','probability_tv_case_mean'],['Raw logit MAE','Centered logit RMSE','Vocabulary probability TV']):
            ax.plot([int(x['prob_bits']) for x in r],[float(x[key]) for x in r],marker='o',label=population);ax.set_title(title);ax.set_xlabel('Block11 probability fraction bits');ax.set_xticks([12,13,14,15]);ax.grid(alpha=.2)
    axes[0].legend();fig.suptitle('Frozen original GPT-2 / equal case weighting (sample results)');fig.tight_layout();fig.savefig(a.results/'precision-errors.png',dpi=170);plt.close(fig)
    rows=list(csv.DictReader((a.results/'range-extrema.csv').open()))
    fig,ax=plt.subplots(figsize=(8,4))
    for stage in ['input','attention_projection','shared','output']:
        r=sorted([x for x in rows if x['variant']=='15' and x['stage']==stage and int(x['layer'])<12],key=lambda x:int(x['layer']))
        ax.plot([int(x['layer']) for x in r],[int(x['signed_bits']) for x in r],marker='o',label=stage)
    ax.axhline(25,color='gray',linestyle='--',label='signed25 (Q12 only)');ax.set_xlabel('Zero-based Block');ax.set_ylabel('Observed encoded signed bits');ax.set_title('Q15 baseline: Q12 states vs Q51 attention projection');ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(a.results/'observed-widths.png',dpi=170)
if __name__=='__main__':main()
