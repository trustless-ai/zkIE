"""Offline sufficient integer bounds; no proof, verifier, or constraint changes."""
import sys,math,csv,json,argparse,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from common.capacity import normalization_column_intervals,linear_intervals,interval_rescale,rescale_admission,normalizer_input_capacity,ceil_sqrt,CENTER
from common.precision import derived,normalization_energy_columns
from common.gpt2 import bits,sha
from common.dataset import dump
MODES=('r1','r1r2','r1r2r3')

def write(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def maxabs(lo,hi):return np.maximum(abs(lo),abs(hi))

def opnorm_bound(w):
    w=np.asarray(w,dtype=object);a=abs(w)
    return ceil_sqrt(min(int((w*w).sum()),int(a.sum(0).max())*int(a.sum(1).max())))

def main():
    ap=argparse.ArgumentParser()
    for k in ('configs','out','gelu-table'):ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    head=dict(np.load(a.configs/'head.npz'));elo=head['embedding'].min(0).astype(object)+head['position'].min(0);ehi=head['embedding'].max(0).astype(object)+head['position'].max(0)
    table=np.fromfile(a.gelu_table,dtype='<i8');cl,ch=int(table.min()),int(table.max())
    t=math.isqrt(768<<48);lnorm=(t+4095)//4096+ceil_sqrt(767)
    rows=[];ports=[];rescale=[];norm=[]
    for mode in MODES:
        for bucket in (16,64,512,1024):
            rlo,rhi=elo.copy(),ehi.copy()
            for layer in range(12):
                p=dict(np.load(a.configs/f'{mode}-{layer}.npz'));pb=12 if layer==11 else 15;d=derived(p['qkv_fraction_bits'],pb)
                qr=[normalization_column_intervals(p[f'wq{j}'],p[f'bq{j}']) for j in range(3)]
                qb=[maxabs(*r).reshape(12,64) for r in qr]
                norms=[]
                for j in range(3):
                    norms.append([lnorm*opnorm_bound(p[f'wq{j}'][1:,h*64:(h+1)*64])+ceil_sqrt(sum(int(x)**2 for x in p[f'bq{j}'][h*64:(h+1)*64])) for h in range(12)])
                    if bucket==64:
                        old=normalization_energy_columns(p[f'wq{j}'],p[f'bq{j}'])
                        for c,(lo,hi) in enumerate(zip(*qr[j])):
                            target=28 if j==2 else 29
                            ports.append(dict(mode=mode,layer=layer,kind='qkv'[j],head=c//64,channel=c%64,fraction_bits=int(p['qkv_fraction_bits'][j]),lo=int(lo),hi=int(hi),old_abs=int(old[c]),new_abs=int(max(abs(lo),abs(hi))),target_sufficient=-(1<<(target-1))<=lo and hi<(1<<(target-1))))
                sb=max(min(sum(int(x)*int(y) for x,y in zip(qb[0][h],qb[1][h])),norms[0][h]*norms[1][h]) for h in range(12))
                ps=(1<<pb)+math.ceil(2*(1<<pb)/16384)+bucket
                vlo,vhi=qr[2];ctxlo=np.minimum(vlo,0)*ps;ctxhi=np.maximum(vhi,0)*ps
                olo,ohi=linear_intervals(ctxlo,ctxhi,p['wo'],p['bo'])
                # A different sufficient Cauchy bound on each head's contribution.
                normop=[]
                for c in range(768):
                    normop.append(ps*sum(norms[2][h]*ceil_sqrt(sum(int(x)**2 for x in p['wo'][h*64:(h+1)*64,c])) for h in range(12)))
                normop=np.array(normop,dtype=object);olo=np.maximum(olo,p['bo']-normop);ohi=np.minimum(ohi,p['bo']+normop)
                rshift=d['residual_shift'];ashift=1<<(rshift-1);den=1<<rshift
                oqlo=(olo+ashift)//den;oqhi=(ohi+ashift)//den;slo=rlo+oqlo;shi=rhi+oqhi
                flo,fhi=normalization_column_intervals(p['wf'],p['bf'].astype(object)*4096)
                glo=np.full(3072,cl,dtype=object);ghi=4*np.maximum((fhi+2048)//4096,0)+ch
                mlo,mhi=linear_intervals(glo,ghi,p['wp'],p['bp'].astype(object)*16384)
                mql=(mlo+8192)//16384;mqh=(mhi+8192)//16384;outlo=slo+mql;outhi=shi+mqh
                for label,lo,hi in [('ln1',rlo,rhi),('ln2',slo,shi)]:
                    b=int(max(maxabs(lo,hi)));n=normalizer_input_capacity(b)
                    norm.append(dict(mode=mode,bucket=bucket,layer=layer,normalizer=label,**n,input_bits=bits(int(min(lo)),int(max(hi))),signed22_producer_sufficient=int(min(lo))>=-(1<<21) and int(max(hi))<(1<<21),assumed_signed22_radicand=normalizer_input_capacity(1<<21)['radicand_bound'],premise='energy-based bounds below are conditional on integer normalizer relations, not an established production contract'))
                for label,lo,hi,s in [('attention',int(min(olo)),int(max(ohi)),rshift),('mlp',int(min(mlo)),int(max(mhi)),14)]:
                    rescale.append(dict(mode=mode,bucket=bucket,layer=layer,stage=label,source_lo=lo,source_hi=hi,**rescale_admission(lo,hi,s)))
                rows.append(dict(mode=mode,bucket=bucket,layer=layer,**{k+'_fraction':v for k,v in d.items()},q_bound=int(max(qb[0].flat)),k_bound=int(max(qb[1].flat)),v_bound=int(max(qb[2].flat)),score_bound=sb,score_natural_sufficient=sb<=1<<62,score_centered=sb<=CENTER,probability_sum_bound=ps,projection_lo=int(min(olo)),projection_hi=int(max(ohi)),projection_term_bound=int(max((np.maximum(abs(ctxlo),abs(ctxhi))[:,None]*abs(p['wo'].astype(object))).flat)),projection_accum_centered=int(min(olo))>=-CENTER and int(max(ohi))<=CENTER,mlp_lo=int(min(mlo)),mlp_hi=int(max(mhi)),mlp_centered=int(min(mlo))>=-CENTER and int(max(mhi))<=CENTER,input_lo=int(min(rlo)),input_hi=int(max(rhi)),shared_lo=int(min(slo)),shared_hi=int(max(shi)),output_lo=int(min(outlo)),output_hi=int(max(outhi)),output_signed22_sufficient=int(min(outlo))>=-(1<<21) and int(max(outhi))<(1<<21)))
                rlo,rhi=outlo,outhi
    for name,r in [('static',rows),('ports',ports),('rescale',rescale),('normalizer',norm)]:write(a.out/(name+'.csv'),r)
    dump(a.out/'manifest.json',dict(source_sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),production_pin='a3ff958439a18b6c3e403103798939e5084d77ab',config_hash=sha(a.configs/'manifest.json'),scope='conditional sufficient interval arithmetic; failures do not establish an attainable model overflow; no constraints amended'))
if __name__=='__main__':main()
