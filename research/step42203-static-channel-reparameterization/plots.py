import argparse,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);a=p.parse_args()
    rows=list(csv.DictReader((a.results/'metric-summary.csv').open()));modes=['baseline','remove_bias','center','qk_pow2','qk_real','qk_vo']
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for ax,key,title in zip(axes,['mae','centered_rmse','probability_tv'],['Raw logits MAE','Centered logits RMSE','Vocabulary probability TV']):
        for split in ['calibration','old_holdout','new_holdout']:
            vals=[float(next(r[key] for r in rows if r['mode']==m and r['split']==split and r['reference']=='fp32')) for m in modes]
            ax.plot(modes,vals,'o-',label=split)
        ax.set_title(title);ax.tick_params(axis='x',rotation=45);ax.grid(alpha=.2)
    axes[0].legend();fig.suptitle('Case-weighted metrics; same FP32 reference, not population guarantees');fig.tight_layout();fig.savefig(a.results/'precision.png',dpi=160)
    plt.close(fig)
    rows=list(csv.DictReader((a.results/'contract-summary.csv').open()));fig,axes=plt.subplots(1,3,figsize=(15,4))
    for ax,kind in zip(axes,['q','k','v']):
        for split in ['calibration','old_holdout','new_holdout']:
            vals=[int(next(r['violating_layer_channels'] for r in rows if r['mode']==m and r['split']==split and r['kind']==kind)) for m in modes]
            ax.plot(modes,vals,'o-',label=split)
        ax.set_title(kind.upper()+' observed violating layer/channels');ax.tick_params(axis='x',rotation=45);ax.grid(alpha=.2)
    axes[0].legend();fig.tight_layout();fig.savefig(a.results/'contracts.png',dpi=160)
if __name__=='__main__':main()
