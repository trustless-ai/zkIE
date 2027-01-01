"""Review tables from frozen configs and completed aggregates; no inference."""
import sys,csv,json,argparse,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from common.gpt2 import bits,sha
from common.dataset import dump
from capacity import write

def read(path):
    with Path(path).open() as f:return list(csv.DictReader(f))
def yes(v):return str(v).lower()=='true'

def main():
    ap=argparse.ArgumentParser()
    for k in ['configs','aggregate','capacity']:ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();ranges=read(a.aggregate/'tensor-ranges.csv');stat=read(a.capacity/'producer-static.csv');viol=read(a.aggregate/'violations.csv') if (a.aggregate/'violations.csv').exists() else []
    cfg=json.loads((a.configs/'config.json').read_text());ports=[];encodings=[];review={}
    semantic=dict(rule=cfg['rule'],calibration=cfg['calibration'],layers=[{k:v for k,v in l.items() if k!='seconds'} for l in cfg['layers']])
    dump(a.aggregate/'semantic-config.json',semantic)
    for layer in cfg['layers']:
        mode=layer['mode'];i=layer['layer'];p=dict(np.load(a.configs/f'{mode}-{i}.npz'))
        for j,kind in enumerate('qkv'):
            info=layer['ports'][j];rr=[r for r in ranges if r['mode']==mode and int(r['layer'])==i and r['stage']==kind]
            assert int(p['qkv_fraction_bits'][j])==info['fraction_bits']
            assert all(int(r['fraction_bits'])==info['fraction_bits'] for r in rr)
            w=p[f'wq{j}'];b=p[f'bq{j}']
            ports.append(dict(mode=mode,layer=i,kind=kind,weight_fraction_bits=info['weight_fraction_bits'],weight_signed_bits=bits(w.min(),w.max()),weight_min=int(w.min()),weight_max=int(w.max()),bias_fraction_bits=info['fraction_bits'],bias_signed_bits=bits(b.min(),b.max()),output_fraction_bits=info['fraction_bits'],target_signed_bits=info['target_signed_bits'],observed_signed_bits=max(int(r['bits']) for r in rr),observed_min=min(int(r['min']) for r in rr),observed_max=max(int(r['max']) for r in rr),calibration_min=info['calibration_min'],calibration_max=info['calibration_max'],outside_elements=sum(int(r['outside_elements']) for r in rr),old_heldout_outside_elements=sum(int(r['outside_elements']) for r in rr if r['split']=='old_holdout'),new_heldout_outside_elements=sum(int(r['outside_elements']) for r in rr if r['split']=='new_holdout')))
        for key,x in p.items():
            if x.ndim<1:continue
            encodings.append(dict(mode=mode,layer=i,parameter=key,shape=str(list(x.shape)),min=int(x.min()),max=int(x.max()),signed_bits=bits(x.min(),x.max()),bytes=x.nbytes,array_sha256=hashlib.sha256(x.astype('<i8').tobytes()).hexdigest()))
    for mode in ('r1','r1r2r3'):
        rr=[r for r in ranges if r['mode']==mode];ss=[r for r in stat if r['mode']==mode];vv=[r for r in viol if r['mode']==mode]
        stages={}
        for kind in ['input','shared','output','q','k','v','score','attention_projection','fc','gelu','projection','final_tied_affine']:
            q=[r for r in rr if r['stage']==kind]
            stages[kind]=dict(max_signed_bits=max(int(r['bits']) for r in q),beyond_center_case_layers=sum(int(r['beyond_center_cases']) for r in q),outside_signed22_elements=sum(int(r['outside_signed22']) for r in q),fraction_bits=sorted({int(r['fraction_bits']) for r in q}))
        failures={}
        for kind in 'qkv':
            q=[r for r in vv if r['stage']==kind];failures[kind]={split:dict(cases=len({r['case'] for r in q if r['split']==split}),case_layers=sum(r['split']==split for r in q),elements=sum(int(r['outside_elements']) for r in q if r['split']==split)) for split in ['calibration','old_holdout','new_holdout']}
        flags=[k for k in ss[0] if k.endswith('_sufficient') or k=='rescale_61_guard']
        review[mode]=dict(observed=stages,violations=failures,conditional_static_failed_rows_out_of48={k:sum(not yes(r[k]) for r in ss) for k in flags},min_reciprocal_B=min(int(r['min']) for r in rr if r['stage'].endswith('.scale')),note='different fraction bits cannot be compared as a single real-unit range; see per-layer table; promoted old residual is only an offline equivalence control')
    slots=read(a.capacity/'slot-estimates.csv')
    for r in slots:
        s=int(r['new_softmax_remainder_bits']);tail=62-s;domain=16*int(r['bucket'])**2
        r.update(old_tail_low_bits=25,new_tail_low_bits=tail,tail_bit_slots_added=domain*(tail-25),joint_low_bit_slots_saved=domain*(62-s-tail),old_chunk16_queries_per_element=5,new_chunk16_queries_per_element=(s+15)//16+(tail+15)//16)
    write(a.aggregate/'joint-slot-estimates.csv',slots)
    write(a.aggregate/'port-evaluation.csv',ports);write(a.aggregate/'encoded-parameter-ranges.csv',encodings)
    dump(a.aggregate/'review-summary.json',review)
if __name__=='__main__':main()
