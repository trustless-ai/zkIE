"""Plots from completed aggregate tables; never invokes model inference."""
import csv,gzip,argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def read(root,name):
    p=root/name
    with (p.open() if p.exists() else gzip.open(str(p)+'.gz','rt')) as f:return list(csv.DictReader(f))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--results',type=Path,required=True);r=ap.parse_args().results
    modes=('r1','r1r2','r1r2r3');ports=read(r,'port-config.csv')
    fig,axes=plt.subplots(1,3,figsize=(10,6),constrained_layout=True)
    for ax,mode in zip(axes,modes):
        a=np.zeros((12,3),dtype=int)
        for p in ports:
            if p['mode']==mode:a[int(p['layer']),'qkv'.index(p['kind'])]=int(p['fraction_bits'])
        im=ax.imshow(a,vmin=22,vmax=24,cmap='viridis');ax.set_title(mode);ax.set_xticks(range(3),list('QKV'));ax.set_yticks(range(12));ax.set_ylabel('Block (zero-based)')
        for i in range(12):
            for j in range(3):ax.text(j,i,str(a[i,j]),ha='center',va='center',color='black' if a[i,j]>22 else 'white')
    fig.colorbar(im,ax=axes,label='frozen output fraction bits');fig.savefig(r/'port-precisions.png',dpi=160);plt.close(fig)
    rows=read(r,'metrics-summary.csv');fig,axes=plt.subplots(1,3,figsize=(12,4),constrained_layout=True)
    for ax,key,title in zip(axes,('mae','centered_rmse','probability_tv'),('Raw logits MAE','Centered logits RMSE','Probability TV')):
        for i,co in enumerate(('historical_holdout','long_holdout')):
            vals=[float(next(x for x in rows if x['mode']==m and x['cohort']==co and x['reference']=='fp32')[key]) for m in modes]
            ax.bar(np.arange(3)+(i-.5)*.35,vals,width=.35,label=co)
        ax.set_xticks(range(3),modes);ax.set_title(title);ax.grid(axis='y',alpha=.2)
    axes[0].legend(fontsize=8);fig.suptitle('405 historical / 24 new long holdouts: equal-case mean, not static bounds');fig.savefig(r/'ablation-quality.png',dpi=160);plt.close(fig)
if __name__=='__main__':main()
