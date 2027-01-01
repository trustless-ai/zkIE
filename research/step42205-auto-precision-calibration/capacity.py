"""Conditional sufficient integer capacity; no cryptographic/proof analysis."""
import sys,csv,json,math,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from common.precision import normalization_energy_columns,derived
from common.gpt2 import CENTER,bits,sha
from common.dataset import dump

def write(path,rows):
    rows=list(rows)
    with Path(path).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def rounded_bound(x,s):return int(x) if s==0 else (int(x)+(1<<(s-1)))//(1<<s)

def main():
    ap=argparse.ArgumentParser()
    for k in ['configs','out','gelu-table']:ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    h=dict(np.load(a.configs/'head.npz'));initial=int(np.max(abs(h['embedding']).max(0)+abs(h['position']).max(0)))
    eps=128849;t=math.isqrt(768<<48);corr=max(abs(int(x)) for x in np.fromfile(a.gelu_table,dtype='<i8'))
    rows=[];channels=[];slots=[]
    for mode in ('r1','r1r2r3'):
        for bucket in (16,64,512,1024):
            residual=initial
            for layer in range(12):
                p=dict(np.load(a.configs/f'{mode}-{layer}.npz'));pb=12 if layer==11 else 15;d=derived(p['qkv_fraction_bits'],pb)
                qkv=[normalization_energy_columns(p[f'wq{j}'],p[f'bq{j}']) for j in range(3)]
                q,k,v=[b.reshape(12,64) for b in qkv]
                sb=max(int(z) for z in (q*k).sum(-1));ps=(1<<pb)+math.ceil(2*(1<<pb)/16384)+bucket
                ctx=v.reshape(768)*ps;wo=abs(p['wo'].astype(object));op=ctx@wo+abs(p['bo'].astype(object));ob=int(max(op));oq=rounded_bound(ob,d['residual_shift']);shared=residual+oq
                fc=normalization_energy_columns(p['wf'],p['bf'].astype(object)*4096)
                gelu=np.array([4*rounded_bound(b,12)+corr for b in fc],dtype=object);wp=abs(p['wp'].astype(object));mp=gelu@wp+abs(p['bp'].astype(object))*16384;mb=int(max(mp));out=shared+rounded_bound(mb,14)
                r=dict(mode=mode,bucket=bucket,layer=layer,**{k+'_fraction_bits':v for k,v in d.items() if k not in ('softmax_shift','residual_shift')},input_abs_bound=residual,input_bits=bits(-residual,residual),ln1_radicand_bound=767*residual*residual+eps,ln1_center_sufficient=767*residual*residual+eps<=CENTER,ln1_B_positive_sufficient=math.isqrt(767*residual*residual+eps)+1<=t,q_bound=int(max(q.flat)),k_bound=int(max(k.flat)),v_bound=int(max(v.flat)),q_signed29_sufficient=int(max(q.flat))<(1<<28),k_signed29_sufficient=int(max(k.flat))<(1<<28),v_signed28_sufficient=int(max(v.flat))<(1<<27),score_bound=sb,score_natural_sufficient=sb<=(1<<62),score_center_sufficient=sb<=CENTER,c_upper_conditional=sb+(16<<d['score']),delta_abs_conditional=2*sb+(16<<d['score']),softmax_shift=d['softmax_shift'],probability_sum_bound=ps,context_bound=int(max(ctx)),projection_term_bound=int(max((ctx[:,None]*wo).flat)),projection_accum_bound=ob,projection_center_sufficient=ob+(1<<(d['residual_shift']-1))<=CENTER,rescale_shift=d['residual_shift'],rescale_quotient_bits=bits(-oq,oq),rescale_61_guard=bits(-oq,oq)+d['residual_shift']<=61,shared_bound=shared,ln2_radicand_bound=767*shared*shared+eps,ln2_center_sufficient=767*shared*shared+eps<=CENTER,ln2_B_positive_sufficient=math.isqrt(767*shared*shared+eps)+1<=t,fc_bound=int(max(fc)),gelu_bound=int(max(gelu)),mlp_term_bound=int(max((gelu[:,None]*wp).flat)),mlp_bound=mb,mlp_center_sufficient=mb+(1<<13)<=CENTER,output_bound=out,output_bits=bits(-out,out),output_signed22_sufficient=out<(1<<21))
                rows.append(r)
                if bucket==64:
                    for j,kind in enumerate('qkv'):
                        for ch,b in enumerate(qkv[j]):channels.append(dict(mode=mode,layer=layer,kind=kind,head=ch//64,channel=ch%64,bound=int(b),target_sufficient=int(b)<1<<(27 if kind=='v' else 28)))
                slots.append(dict(mode=mode,bucket=bucket,layer=layer,old_softmax_remainder_bits=37,new_softmax_remainder_bits=d['softmax_shift'],conditional_remainder_bit_slots_saved=16*bucket*bucket*(37-d['softmax_shift']),old_attention_rescale_shift=36 if layer==11 else 39,new_attention_rescale_shift=d['residual_shift'],conditional_rescale_bit_slots_saved=bucket*768*((36 if layer==11 else 39)-d['residual_shift']),old_qkv_target_bits='29/29/28',new_qkv_target_bits='29/29/28',extra_runtime_rescales=0,status='layout arithmetic only; not measured witness/proof savings'))
                residual=out
    write(a.out/'producer-static.csv',rows);write(a.out/'qkv-static.csv',channels);write(a.out/'slot-estimates.csv',slots)
    dump(a.out/'capacity-manifest.json',dict(config_manifest_sha=sha(a.configs/'manifest.json'),center=CENTER,initial_residual_bound=initial,scope='sufficient conditional bounds, not sample extrema; failed condition is not an overflow counterexample; all norm/linear/softmax assumptions must be discharged before production',epsilon=eps,scale_numerator=t))
if __name__=='__main__':main()
