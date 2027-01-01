"""Sufficient integer bounds using frozen encoded weights, never sample extrema."""
from rotation import *
from common.dataset import dump
from common.gpt2 import CENTER,sha,bits
from analyze import csv_write
from math import isqrt
import argparse
T=isqrt(768<<48);EPS=round(768*1e-5*(1<<24))

def ceil_sqrt(n):
    r=isqrt(int(n));return r+(r*r<n)

def energy_columns(w,bias):
    w=np.asarray(w,dtype=object)[1:];b=np.asarray(bias,dtype=object)
    sq=(w*w).sum(0);l1=abs(w).sum(0)
    # Ceil sqrt(T² sumw²)/4096; each floor residual contributes <sumabs(w).
    return np.array([(ceil_sqrt(T*T*int(s))+4095)//4096+int(a)+abs(int(bb)) for s,a,bb in zip(sq,l1,b)],dtype=object)

def rescale_abs(bound,shift):
    if shift<0:return int(bound)<<-shift
    if not shift:return int(bound)
    return (int(bound)+(1<<(shift-1)))//(1<<shift)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--configs',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--gelu-table',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    correction=np.fromfile(a.gelu_table,dtype="<i8");assert len(correction)==20481
    correction_bound=max(abs(int(x)) for x in correction)
    row=[]
    for b in [21,22,23,24,25]:
        s=767*(1<<(2*b-2));d=isqrt(s+EPS)+1
        row.append(dict(input_signed_bits=b,square_single=1<<(2*b-2),square_sum=s,epsilon=EPS,sum_epsilon=s+EPS,sqrt_upper=d,sqrt_square=d*d,adjacent_square=(d+1)**2,all_fit_center=(d+1)**2<=CENTER,positive_B_sufficient=d<=T,root_unsigned_bits=d.bit_length(),radicand_unsigned_bits=(s+EPS).bit_length(),B_max=T//(isqrt(EPS)+1),normalize_numerator_bound=T,normalize_output_abs=(T+4095)//4096))
    csv_write(a.out/'normalization-static.csv',row)
    slots=[]
    for length in [16,64,512,1024]:
        for width in [21,22,25]:
            slots.append(dict(length=length,target_signed_bits=width,normalized_rows=24*length+1,element_range_slots=(24*length+1)*768*width,saving_vs25=(24*length+1)*768*(25-width),chunk16_query_slots=(24*length+1)*768*((width+15)//16),top_chunk_bits=width-16*((width-1)//16),removed_mean_scalars=24*length+1,status='conditional binary-layout arithmetic only; not measured proof/witness savings'))
    csv_write(a.out/'range-slot-estimate.csv',slots)
    hs=dict(np.load(a.configs/'head.npz'));emb=hs['embedding'];pos=hs['position']
    initial=int(np.max(abs(emb).max(0)+abs(pos).max(0)))
    rows=[];channel=[]
    for mode in MODES[1:]:
        for bucket in [16,64,512,1024]:
            residual=initial
            for layer in range(12):
                p=dict(np.load(a.configs/f'{mode}-{layer}.npz'));f=12 if layer==11 else 15;pf=36+f
                qkv=energy_columns(p['wq'],p['bq'].astype(object)*4096)
                q,k,v=qkv.reshape(3,12,64);score=max(int(x) for x in (q*k).sum(-1))
                ps=(1<<f)+((2*(1<<f)+(1<<14)-1)//(1<<14))+bucket
                ctx=v.reshape(768)*ps;wo=abs(p['wo'].astype(object));projection=ctx@wo+abs(p['bo'].astype(object))
                term=max(int(x) for x in (ctx[:,None]*wo).flat);op=max(int(x) for x in projection);oq=rescale_abs(op,pf-12);shared=residual+oq
                fc=energy_columns(p['wf'],p['bf'].astype(object)*4096)
                # Exact maximum of the frozen encoded correction table; no sample bound.
                ge=np.array([4*rescale_abs(x,12)+correction_bound for x in fc],dtype=object)
                wp=abs(p['wp'].astype(object));mp=ge@wp+abs(p['bp'].astype(object))*16384
                mt=max(int(x) for x in (ge[:,None]*wp).flat);mo=max(int(x) for x in mp);out=shared+rescale_abs(mo,14)
                rows.append(dict(mode=mode,bucket=bucket,layer=layer,input_abs_bound=residual,input_signed_bits=bits(-residual,residual),ln1_square_sum_bound=767*residual*residual+EPS,ln1_radicand_center_sufficient=767*residual*residual+EPS<=CENTER,ln1_positive_B_sufficient=isqrt(767*residual*residual+EPS)+1<=T,q_abs_bound=max(q.flat),k_abs_bound=max(k.flat),v_abs_bound=max(v.flat),q_target_sufficient=max(q.flat)<1<<28,k_target_sufficient=max(k.flat)<1<<28,v_target_sufficient=max(v.flat)<1<<27,score_bound=score,c_lower_bound=-score,c_upper_bound=score+(12<<51),valid_delta_lower_bound=-2*score-(12<<51),valid_delta_upper_bound=0,mask_sentinel=-(1<<62),score_natural_sufficient=score<=1<<62,probability_sum_bound=ps,context_bound=max(ctx),attention_term_bound=term,attention_accum_bound=op,attention_center_sufficient=op+(1<<(pf-13))<=CENTER,attention_q12_bound=oq,rescale_61_guard=bits(-oq,oq)+(pf-12)<=61,shared_bound=shared,ln2_square_sum_bound=767*shared*shared+EPS,ln2_radicand_center_sufficient=767*shared*shared+EPS<=CENTER,ln2_positive_B_sufficient=isqrt(767*shared*shared+EPS)+1<=T,fc_bound=max(fc),gelu_bound=max(ge),mlp_term_bound=mt,mlp_accum_bound=mo,mlp_center_sufficient=mo+(1<<13)<=CENTER,output_bound=out,output_signed_bits=bits(-out,out),next_signed21_sufficient=out<(1<<20),next_signed22_sufficient=out<(1<<21)))
                if bucket==64:
                    for j,kind in enumerate('qkv'):
                        for ch,x in enumerate(qkv[j*768:(j+1)*768]):channel.append(dict(mode=mode,layer=layer,kind=kind,head=ch//64,channel=ch%64,abs_bound=int(x),target_sufficient=int(x)<(1<<(27 if kind=='v' else 28))))
                residual=out
    # Convert numpy scalars before JSON/CSV; all large bounds remain exact decimal integers.
    rows=[{k:int(v) if isinstance(v,np.integer) else v for k,v in r.items()} for r in rows]
    final_aff=energy_columns(hs['tied_transform'],np.zeros(768,dtype=object))
    final_q=np.array([(int(x)+4095)//4096 for x in final_aff],dtype=object)+abs(hs['tied_bias'].astype(object))
    # Include all static vocabulary columns; no floating approximation in sums.
    logits=final_q@abs(hs['embedding'].astype(object)).T
    dump(a.out/'shared-head-static.json',dict(affine_numerator_bound=int(max(final_aff)),affine_q12_bound=int(max(final_q)),logit_q24_bound=int(max(logits)),center_sufficient=int(max(logits))<=CENTER,extra_affine_products=768*768,head_products=768*50257,shared_embedding_int64_bytes=hs['embedding'].nbytes,extra_affine_int64_bytes=hs['tied_transform'].nbytes+hs['tied_bias'].nbytes,fused_extra_int64_bytes=hs['fused_weight'].nbytes+hs['fused_bias'].nbytes))
    csv_write(a.out/'producer-static.csv',rows);csv_write(a.out/'qkv-static.csv',channel)
    dump(a.out/'capacity-manifest.json',dict(config_manifest_sha=sha(a.configs/'manifest.json'),center=CENTER,initial_residual_abs_bound=initial,scope='conditional sufficient bounds; failed sufficient bound is not a constructed overflow; production contracts unchanged',gelu_correction_bound=correction_bound,gelu_table_sha=sha(a.gelu_table),native_buckets=[16,64,512],research_only_length=1024))
if __name__=='__main__':main()
