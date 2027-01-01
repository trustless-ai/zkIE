"""Standalone review figures from already completed aggregate CSVs."""
import csv,gzip,argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def read(root,name):
    path=root/name
    if path.exists():
        with path.open() as f:return list(csv.DictReader(f))
    with gzip.open(str(path)+'.gz','rt') as f:return list(csv.DictReader(f))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--results',type=Path,required=True);a=ap.parse_args();r=a.results
    ports=read(r,'port-config.csv');fig,axes=plt.subplots(1,2,figsize=(8,6),constrained_layout=True)
    for ax,mode in zip(axes,('r1','r1r2r3')):
        rows=[p for p in ports if p['mode']==mode];m=np.zeros((12,3),dtype=int)
        for p in rows:m[int(p['layer']),'qkv'.index(p['kind'])]=int(p['fraction_bits'])
        im=ax.imshow(m,vmin=20,vmax=24,cmap='viridis');ax.set_xticks(range(3),['Q','K','V']);ax.set_yticks(range(12));ax.set_ylabel('Block (zero-based)');ax.set_title(mode+' output fraction bits')
        for i in range(12):
            for j in range(3):ax.text(j,i,str(m[i,j]),ha='center',va='center',color='black' if m[i,j]>=23 else 'white')
    fig.colorbar(im,ax=axes,label='fraction bits');fig.savefig(r/'port-precision.png',dpi=160);plt.close(fig)
    metrics=read(r,'metrics-summary.csv');modes=['fixed_unrotated','fixed_r1','r1','fixed_r1r2r3','r1r2r3'];labels=['Unrotated','R1 fixed','R1 auto','R1R2R3 fixed','R1R2R3 auto']
    fig,axes=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
    for ax,key,title in zip(axes,['mae','centered_rmse','probability_tv'],['Raw logits MAE','Centered logits RMSE','Probability TV']):
        rs=[next(x for x in metrics if x['mode']==m and x['reference']=='fp32' and x['split']=='all') for m in modes]
        ax.bar(range(5),[float(x[key]) for x in rs],color=['#777777','#a6cee3','#1f78b4','#b2df8a','#33a02c']);ax.set_xticks(range(5),labels,rotation=35,ha='right');ax.set_title(title);ax.grid(axis='y',alpha=.2)
    fig.suptitle('429-case equal-weight means; measured samples, not universal bounds');fig.savefig(r/'precision-quality.png',dpi=160);plt.close(fig)
if __name__=='__main__':main()
