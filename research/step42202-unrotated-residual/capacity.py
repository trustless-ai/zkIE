#!/usr/bin/env python3
"""Exact conditional interval arithmetic, NOT a production contract change."""
from shared import *
import argparse,math,csv
N=768;E=128849;TARGET=464943848;CENTER=c.CENTER

def ln_bounds(bits):
    half=1<<(bits-1);span=2*half-1
    # Popoviciu + floor-mean residual: S <= N*span^2/4 + N.
    square=(N*span*span+3)//4+N;rad=square+E;sqrt_bits=2*((rad.bit_length()+1)//2)
    root=math.isqrt(rad);bmax=TARGET//(math.isqrt(E)+1)
    zlo=-((TARGET-1+4095)//4096);zhi=(TARGET-1)//4096
    # Existing Config floor_config, deliberately distinct from tight derivation.
    bw=(TARGET//64).bit_length();first=span*((1<<bw)-1);z=(first+4095)//4096
    num=max(first,z*65536);quo=(num+4095)//4096
    return dict(input_bits=bits,mean_sum_min=-N*half,mean_sum_max=N*(half-1),mean_remainder_max=N-1,centered_abs=span,
        element_square_max=span*span,loose_row_square=N*span*span,square_sum_bound=square,epsilon=E,radicand_bound=rad,
        minimum_even_sqrt_bits=sqrt_bits,root_max=root,b_max_tight=bmax,b_max_current_encoded=(1<<bw)-1,
        normalize_numerator_abs=TARGET-1,z_min=zlo,z_max=zhi,current_floor_numerator_bits=num.bit_length()+1,current_floor_quotient_bits=quo.bit_length()+1,
        conditional_shared_floor_numerator_bits=(113512*65536).bit_length()+1,conditional_shared_floor_quotient_bits=ceil_div(113512*65536,4096).bit_length()+1,
        mean_sum_field_safe=2*N*half+1024<CENTER,square_sum_field_safe=N*span*span+E<CENTER,
        sqrt58_sufficient=rad<1<<58,input_guard_accepts=bits<=24)

def affine_ln(g,b):
    zlo=-((TARGET-1+4095)//4096);zhi=(TARGET-1)//4096
    a=np.minimum(zlo*g,zhi*g)//4096+b;z=np.maximum(zlo*g,zhi*g)//4096+b
    return a,z

def linear(lo,hi,w,b):
    pos=np.maximum(w,0);neg=np.minimum(w,0)
    return c.add(c.add(c.matmul(lo,pos),c.matmul(hi,neg)),b),c.add(c.add(c.matmul(hi,pos),c.matmul(lo,neg)),b)

def ln_linear_energy(g,b,w,bias):
    # ||(x-A)B||_2 < TARGET follows before any output range assumption.
    # Two Floor errors contribute sum|gW|/4096 + sum|W|. Use integer sqrt
    # and ceilings, never a floating underestimated capacity bound.
    gw=c.mul(g[:,None],w)
    squares=c.mul(gw,gw)
    sq=np.asarray([sum(map(int,squares[:,j])) for j in range(w.shape[1])],dtype=object)
    l1=np.asarray([sum(abs(int(v)) for v in gw[:,j]) for j in range(w.shape[1])],dtype=object)
    wl=np.abs(w).sum(axis=0)
    radius=np.asarray([ceil_div(math.isqrt(TARGET*TARGET*int(v))+1,1<<24)+ceil_div(int(t),4096)+int(u) for v,t,u in zip(sq,l1,wl)],dtype=np.int64)
    center=c.add(c.matmul(b,w),bias)
    return c.add(center,-radius),c.add(center,radius)

def ceil_div(x,d):return (int(x)+d-1)//d

def rescale_check(bound,shift):
    # Exact mirror of static guard arithmetic, not calling a Prover/Verifier.
    q=ceil_div(bound,1<<shift);bits=max(q.bit_length()+1,2);qlo=-(1<<(bits-1));d=1<<shift;h=d//2
    lo=qlo*d-h;hi=(qlo+(1<<bits)-1)*d+d-1-h
    return dict(bound=int(bound),shift=shift,quotient_bits=bits,combined_bits=bits+shift,dimension_guard=bits+shift<=61,
        centered_source=int(bound)<=CENTER,linked_difference_safe=-int(bound)-hi>=-CENTER and int(bound)-lo<=CENTER,
        aligned_core_difference_safe=(1<<(bits+shift))-1<=CENTER)

def main():
    p=argparse.ArgumentParser();p.add_argument('--snapshot',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    from safetensors.torch import load_file
    state=load_file(str(a.snapshot/'model.safetensors'));assert sha(a.snapshot/'model.safetensors')==c.WEIGHTS_SHA
    ln=[ln_bounds(b) for b in [16,19,20,21,22,23,24,25]];rows=[];lnrows=[]
    for i in range(12):
        q=c.parameters(state,i)
        l1,h1=affine_ln(q['g1'],q['b1']);l2,h2=affine_ln(q['g2'],q['b2'])
        for name,g,b,lo,hi in [('ln1',q['g1'],q['b1'],l1,h1),('ln2',q['g2'],q['b2'],l2,h2)]:
            gn=c.bound(g);bn=c.bound(b);lnrows.append(dict(layer=i,stage=name,gamma_abs=gn,beta_abs=bn,
                original_static_weight_limit_holds=gn<=65536 and bn<=65536,affine_numerator_abs=113512*gn,
                affine_output_min=int(lo.min()),affine_output_max=int(hi.max()),affine_output_bits=c.bits(lo.min(),hi.max())))
        qlo,qhi=linear(l1,h1,q['wq'],c.mul(q['bq'],4096))
        qm=[c.bound(np.r_[qlo[j*768:(j+1)*768],qhi[j*768:(j+1)*768]]) for j in range(3)]
        # Per-feature V interval from actual LN affine and quantized QKV weights.
        vb=np.maximum(np.abs(qlo[1536:]),np.abs(qhi[1536:]))
        score_natural=64*qm[0]*qm[1]
        elo,ehi=ln_linear_energy(q['g1'],q['b1'],q['wq'],c.mul(q['bq'],4096))
        em=[c.bound(np.r_[elo[j*768:(j+1)*768],ehi[j*768:(j+1)*768]]) for j in range(3)]
        evb=np.maximum(np.abs(elo[1536:]),np.abs(ehi[1536:]))
        fc_lo,fc_hi=linear(l2,h2,q['wf'],c.mul(q['bf'],4096));fcmax=c.bound(np.r_[fc_lo,fc_hi])
        # GELU corrected ReLU table: correction [-2786,0] Q14; exact max is read below.
        gt=np.fromfile('/data/zkie/zkie-step42101-evidence/numeric/gelu-correction-q12-q14-c5.i64le',dtype='<i8')
        gl=4*np.maximum(c.rescale(fc_lo,12),0)+int(gt.min());gh=4*np.maximum(c.rescale(fc_hi,12),0)+int(gt.max())
        ml,mh=linear(gl,gh,q['wp'],c.mul(q['bp'],16384));mb=c.bound(np.r_[ml,mh])
        for bucket in [16,64,512,1024]:
            for f in [15,14,13,12]:
                tol=ceil_div(2*(1<<f),1<<14)+bucket;mass=(1<<f)+tol
                # Retained independent signed28 V range; natural propagated range is also shown.
                for origin,vbound in [('retained_signed28',np.full(768,1<<27,dtype=np.int64)),('ln_linear_intervals',vb),('ln_energy',evb)]:
                    cb=c.mul(vbound,mass);bias=q['bo']//(1<<(15-f))
                    terms=c.matmul(cb,np.abs(q['wo']));yb=c.add(terms,np.abs(bias));ybmax=c.bound(yb)
                    r=rescale_check(ybmax,24+f)
                    residual_q12= (1<<24)+ceil_div(ybmax,1<<(24+f))
                    final_bound=residual_q12+ceil_div(mb,1<<14)
                    rows.append(dict(layer=i,bucket=bucket,prob_bits=f,v_bound_source=origin,v_abs_max=c.bound(vbound),
                        q_abs_from_ln=qm[0],k_abs_from_ln=qm[1],v_abs_from_ln=qm[2],q_abs_energy=em[0],k_abs_energy=em[1],v_abs_energy=em[2],score_bound_energy=64*em[0]*em[1],score_bound_from_ln=score_natural,
                        score_bound_from_ln_field_safe=score_natural<=CENTER,retained_signed29_score_bound=1<<62,
                        normalization_tolerance=tol,probability_mass_bound=mass,context_abs=c.bound(cb),projection_abs=ybmax,
                        projection_field_safe=ybmax<=CENTER,residual1_q12_abs=residual_q12,residual1_signed25_proven=residual_q12<(1<<24),
                        fc_abs=fcmax,gelu_abs=c.bound(np.r_[gl,gh]),mlp_projection_abs=mb,mlp_field_safe=mb<=CENTER,
                        final_q12_abs=final_bound,final_signed25_proven=final_bound<(1<<24),**{'rescale_'+k:v for k,v in r.items()}))
    wte=c.quantize(state['wte.weight'].numpy());wpe=c.quantize(state['wpe.weight'].numpy())
    emb_lo=wte.min(axis=0)+wpe.min(axis=0);emb_hi=wte.max(axis=0)+wpe.max(axis=0)
    gf=c.quantize(state['ln_f.weight'].numpy());bf=c.quantize(state['ln_f.bias'].numpy())
    flo,fhi=affine_ln(gf,bf);hl,hh=linear(flo,fhi,wte.T,np.zeros(len(wte),dtype=np.int64))
    lnrows.append(dict(layer=12,stage='final_ln',gamma_abs=c.bound(gf),beta_abs=c.bound(bf),original_static_weight_limit_holds=c.bound(gf)<=65536 and c.bound(bf)<=65536,
        affine_numerator_abs=113512*c.bound(gf),affine_output_min=int(flo.min()),affine_output_max=int(fhi.max()),affine_output_bits=c.bits(flo.min(),fhi.max())))
    dump(a.out/'static-embedding-head.json',dict(embedding_min=int(emb_lo.min()),embedding_max=int(emb_hi.max()),embedding_signed_bits=c.bits(emb_lo.min(),emb_hi.max()),
        source='all original quantized WTE tokens and1024 WPE positions, componentwise interval sum',
        shared_wte_shape=list(wte.shape),shared_wte_sha256=hashlib.sha256(wte.astype('<i8').tobytes()).hexdigest(),
        lm_head_min=int(hl.min()),lm_head_max=int(hh.max()),lm_head_fraction_bits=24,lm_head_centered_safe=c.bound(np.r_[hl,hh])<=CENTER,
        condition='Final Scheme A input/scale relations; does not establish the preceding signed25 producer contract'))
    def write(name,data):
        with (a.out/name).open('w') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    write('static-projection.csv',rows);write('static-ln-affine.csv',lnrows);dump(a.out/'static-ln.json',ln)
    # Bit-plane logical slots only, excluding lookup/chunk protocol costs. Existing
    # mean numerator can be implied; list row/element widths, not PCS predictions.
    costs=[]
    for bucket in [16,64,512,1024]:
        for b,sq in [(16,40),(19,48),(25,58)]:
            d=ln_bounds(b);root=sq//2;row_lanes=bucket if bucket>=32 else bucket*256
            costs.append(dict(bucket=bucket,input_bits=b,sqrt_bits=sq,input_and_mean_bits=b*(bucket*768+bucket),
                sqrt_five_column_range_bits=row_lanes*(2*sq+3*root+2),
                mean_quotient_remainder_slack_bits=row_lanes*(b+20),
                scale_division_six_column_range_bits=row_lanes*(112+3*root),
                normalization_and_affine_quotient_remainder_bits=2*bucket*768*(d['current_floor_quotient_bits']+12),
                tight_normalize_quotient_remainder_bits=bucket*768*(18+12),
                conditional_common_floor_quotient_remainder_bits=2*bucket*768*(22+12),
                label='theoretical logical bit slots; not actual range/PCS memory or timings'))
    write('range-slot-estimate.csv',costs)
    dump(a.out/'capacity-source.json',dict(weights=sha(a.snapshot/'model.safetensors'),script=sha(Path(__file__)),center=CENTER,condition='all input and upstream ranges must be independently enforced; interval failure is not impossibility'))
if __name__=='__main__':main()
