"""Plots from public aggregate CSVs only."""
from shared import *
import argparse,csv

def main():
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);a=p.parse_args()
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def read(name):return list(csv.DictReader((a.results/name).open()))
    rows=read('increments.csv');fig,ax=plt.subplots(figsize=(8,4))
    for ch in CHANNELS:
        means=[];low=[];high=[]
        for layer in range(12):
            v=[float(r['output']) for r in rows if r['mode']=='fp32' and int(r['layer'])==layer and int(r['position'])==0 and int(r['channel'])==ch and not r['case'].startswith('pair')]
            means.append(np.mean(v));low.append(np.quantile(v,.1));high.append(np.quantile(v,.9))
        ax.plot(range(12),means,label=f'channel {ch}');ax.fill_between(range(12),low,high,alpha=.15)
    ax.set(xlabel='Zero-based Block index',ylabel='Token0 post-Residual2 FP32 value',title='300 base cases: mean and 10–90% sample interval');ax.legend();fig.tight_layout();fig.savefig(a.results/'token0-trajectories.png',dpi=160);plt.close(fig)
    rows=read('channel-ranges.csv');v=np.zeros((12,768))
    for r in rows:
        if r['mode']=='fp32':v[int(r['layer']),int(r['channel'])]=int(r['count_gt_128'])
    fig,ax=plt.subplots(figsize=(10,3));im=ax.imshow(np.log1p(v),aspect='auto',interpolation='nearest');ax.set(xlabel='Channel',ylabel='Block index',title='All positions / 300 base cases: log(1 + count of |x| >128)');fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(a.results/'channel-outliers.png',dpi=160);plt.close(fig)
    rows=read('contributions.csv');fig,ax=plt.subplots(figsize=(7,4));data=[]
    for k in [1,5,10,50]:data.append([float(r['abs_over_sum_abs']) for r in rows if r['mode']=='fp32' and int(r['top'])==k and not r['case'].startswith('pair')])
    ax.boxplot(data,tick_labels=['1','5','10','50'],showfliers=False);ax.set(xlabel='Top-k absolute product terms',ylabel='Fraction of sum |activation × weight|',title='Layer2 MLP token0/channel447, 300 cases');fig.tight_layout();fig.savefig(a.results/'contribution-concentration.png',dpi=160);plt.close(fig)
if __name__=='__main__':main()
