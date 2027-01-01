"""Small auditable summaries, preserving per-case CSVs as primary evidence."""
from shared import *
import argparse,csv

def main():
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);a=p.parse_args()
    def read(name):return list(csv.DictReader((a.results/name).open()))
    def stats(v):return dict(min=float(np.min(v)),median=float(np.median(v)),mean=float(np.mean(v)),max=float(np.max(v)))
    samples=read('sample-ranges.csv');ch=read('channel-ranges.csv');pos=read('position-ranges.csv');co=read('contributions.csv');inc=read('increments.csv');wid=read('width-strategies.csv');iv=read('interventions.csv')
    result={'maxima':{},'concentration':{},'contribution':{},'trajectory':{},'width':{},'ablation':{}}
    for mode in ['fp32','q12']:
        rows=[r for r in samples if r['mode']==mode and r['kind']=='base' and r['position']=='all'];result['maxima'][mode]=dict(max_sample=max(rows,key=lambda r:max(abs(float(r['min'])),abs(float(r['max'])))),max_bits=max(int(r['q12_required_bits']) for r in rows))
        for t in THRESHOLDS:
            rows=[r for r in ch if r['mode']==mode];total=sum(int(r[f'count_gt_{t}']) for r in rows);special=sum(int(r[f'count_gt_{t}']) for r in rows if int(r['channel']) in CHANNELS)
            token0=sum(int(r[f'count_gt_{t}']) for r in pos if r['mode']==mode and r['kind']=='base' and int(r['position'])==0)
            result['concentration'][f'{mode}/{t}']=dict(total=total,special=special,special_fraction=special/total if total else None,token0=token0,token0_fraction=token0/total if total else None)
    for mode in ['fp32','integer']:
        result['contribution'][mode]={str(k):stats([float(r['abs_over_sum_abs']) for r in co if r['mode']==mode and int(r['top'])==k and not r['case'].startswith('pair')]) for k in [1,5,10,50]}
        result['contribution'][mode]['cancellation']=stats([float(r['cancellation']) for r in co if r['mode']==mode and r['top']=='1' and not r['case'].startswith('pair')])
        for cidx in CHANNELS:
            result['trajectory'][f'{mode}/{cidx}']=[{stage:stats([float(r[stage]) for r in inc if r['mode']==mode and int(r['channel'])==cidx and int(r['layer'])==l and r['position']=='0' and not r['case'].startswith('pair')]) for stage in ['input','attention_projection','projection','mlp','output']} for l in range(12)]
    for name in sorted(set(r['variant'] for r in wid)):
        rows=[r for r in wid if r['variant']==name and r['kind']=='base']
        result['width'][name]=dict(max_bits=max(int(r['signed_bits']) for r in rows),max_low_bits=max(int(r['low_group_bits']) for r in rows),max_high_bits=max(int(r['high_group_bits']) for r in rows),optimistic_per_case_bits=sum(int(r['observed_uniform_bits']) for r in rows),roundtrip_max_q12_units=max(float(r['roundtrip_max_q12_units']) for r in rows))
    result['paired_width']={}
    for name in sorted(set(r['variant'] for r in wid)):
        rows=[r for r in wid if r['variant']==name and r['kind']=='paired']
        result['paired_width'][name]=dict(max_bits=max(int(r['signed_bits']) for r in rows),max_low_bits=max(int(r['low_group_bits']) for r in rows),max_high_bits=max(int(r['high_group_bits']) for r in rows))
    for chn in CHANNELS+CONTROLS:
        for posn in ['token0','last']:
            rows=[r for r in iv if r['kind']=='causal_downstream_fp32' and int(r['channel'])==chn and float(r['scale'])==0 and int(r['output_position'])!=0 and ((int(r['intervention_position'])==0)==(posn=='token0'))]
            result['ablation'][f'{chn}/{posn}']=dict(cases=len(rows),top1_changed=sum(r['top1_agrees']=='False' for r in rows),**{k:stats([float(r[k]) for r in rows]) for k in ['mae','rmse','centered_rmse','probability_tv']})
    dump(a.results/'key-results.json',result)
if __name__=='__main__':main()
