from shared import *
import argparse,csv
cap=prev.load('capacity22','research/step42202-unrotated-residual/capacity.py')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--snapshot',type=Path,required=True);ap.add_argument('--tables',type=Path,required=True);ap.add_argument('--configs',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    state,exp,gt=setup(a.snapshot,a.tables);rows=[];enc=[]
    for mode in MODES:
        configs=json.loads((a.configs/(mode+'.json')).read_text())['layers'] if mode!='baseline' else [identity() for _ in range(12)]
        for layer,cfg in enumerate(configs):
            p,encoding=transformed(state,layer,mode,cfg)
            old_wo=c.quantize(state[f'h.{layer}.attn.c_proj.weight'].numpy())
            expected_wo=old_wo.astype(float)/np.asarray(cfg['e'])[:,None]
            encoding.update(integer_wo_inverse_scaling_exact=bool(np.array_equal(p['wo'].astype(float),expected_wo)),wo_changed_entries=int(np.count_nonzero(p['wo']!=old_wo)),wo_encoding_delta_max=float(np.max(abs(p['wo'].astype(float)-expected_wo))))
            enc.append(dict(mode=mode,layer=layer,qkv_weight_min=int(p['wq'].min()),qkv_weight_max=int(p['wq'].max()),qkv_weight_signed_bits=c.bits(p['wq'].min(),p['wq'].max()),bias_min=int(p['bq'].min()),bias_max=int(p['bq'].max()),bias_signed_bits=c.bits(p['bq'].min(),p['bq'].max()),wo_min=int(p['wo'].min()),wo_max=int(p['wo'].max()),wo_signed_bits=c.bits(p['wo'].min(),p['wo'].max()),**encoding))
            lo,hi=cap.ln_linear_energy(p['g1'],p['b1'],p['wq'],c.mul(p['bq'],4096));bounds=np.maximum(abs(lo),abs(hi));qm=[c.bound(bounds[j*768:(j+1)*768]) for j in range(3)]
            qlo,qhi=lo[:768],hi[:768];klo,khi=lo[768:1536],hi[768:1536]
            score=max(int(sum(int(a)*int(b) for a,b in zip(bounds[:768].reshape(12,64)[h],bounds[768:1536].reshape(12,64)[h]))) for h in range(12))
            f=12 if layer==11 else 15;pf=36+f
            for bucket in [16,64,512,1024]:
                mass=(1<<f)+cap.ceil_div(2*(1<<f),1<<14)+bucket
                cb=c.mul(bounds[1536:],mass);proj=c.add(c.matmul(cb,np.abs(p['wo'])),np.abs(p['bo']//(1<<(51-pf))));yb=c.bound(proj)
                row=dict(mode=mode,layer=layer,bucket=bucket,prob_bits=f,q_abs=qm[0],k_abs=qm[1],v_abs=qm[2],q_signed29=bool(qlo.min()>=-M and qhi.max()<M),k_signed29=bool(klo.min()>=-M and khi.max()<M),v_signed28=bool(lo[1536:].min()>=-VM and hi[1536:].max()<VM),score_abs=score,score_natural_bound_proven=score<=1<<62,c_search_abs_upper=score+(1<<55),c_contract_sufficient=score<=1<<62,projection_abs=yb,projection_centered=yb<=c.CENTER,projection_weight_maxabs=c.bound(p['wo']),residual_q12_abs=(1<<24)+cap.ceil_div(yb,1<<(pf-12)),basis='conditional LN energy plus actual quantized weights')
                row.update({'rescale_'+k:v for k,v in cap.rescale_check(yb,pf-12).items()});rows.append(row)
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'static-capacity.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    dump(a.out/'encoding.json',enc)
if __name__=='__main__':main()
