"""Contribution ranks and fixed-input comparisons from saved numeric traces."""
from shared import *
from analyze import csvwrite
import argparse

def main():
    p=argparse.ArgumentParser();p.add_argument('--cases',type=Path,required=True);p.add_argument('--traces',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);rows=[];pairs=[];cases=json.loads(a.cases.read_text())
    for case in cases:
        d=np.load(a.traces/case['name']/'layer2-contributions.npz')
        for mode in ['fp','integer']:
            act=d[mode+'_activation'];w=d[mode+'_weight'];product=d[mode+'_product'];order=np.argsort(-np.abs(product),kind='stable')
            for rank,k in enumerate(order[:50]):
                rows.append(dict(case=case['name'],group=case['group'],first_id=case['first_id'],mode=mode,rank=rank+1,k=int(k),activation=float(act[k]),weight=float(w[k]),product=float(product[k]),activation_abs_percentile=float(np.mean(np.abs(act)<=abs(act[k]))),weight_abs_percentile=float(np.mean(np.abs(w)<=abs(w[k]))),activation_abs_max=float(np.abs(act).max()),weight_abs_max=float(np.abs(w).max())))
    for j in range(12):
        group={v['role']:v for v in cases if v.get('pair')==j}
        for mode in ['fp32','q12']:
            base=np.load(a.traces/group['anchor']['name']/f'hidden-{mode}.npy').astype(float)/(4096 if mode=='q12' else 1)
            for role in ['replace_first','replace_suffix','repeat','swap_first_position31']:
                x=np.load(a.traces/group[role]['name']/f'hidden-{mode}.npy').astype(float)/(4096 if mode=='q12' else 1)
                for l in range(12):
                    for ch in CHANNELS:
                        for pos in [0,31,63]:pairs.append(dict(pair=j,role=role,mode=mode,layer=l,channel=ch,position=pos,anchor=float(base[l,pos,ch]),candidate=float(x[l,pos,ch]),difference=float(x[l,pos,ch]-base[l,pos,ch])))
    csvwrite(a.out/'top-contribution-terms.csv',rows);csvwrite(a.out/'paired-position-channels.csv',pairs)
if __name__=='__main__':main()
