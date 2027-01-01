#!/usr/bin/env python3
"""Actual offline .20 entry: all fixed cases, float equivalence then integer study."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import argparse,hashlib,importlib.util,json,math,time
from pathlib import Path
import numpy as np
from no_inverse import ROOT,rotate,zero_rms,fused_parameters,head_parameters,integer_heads,EPSILON,SCALE_NUMERATOR
from metrics import summary,errors
spec=importlib.util.spec_from_file_location('census18',ROOT/'research/step4218-numeric-census/census.py')
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)


def fp_run(ids,params,head):
    import torch
    def tensor(x):return torch.from_numpy(np.ascontiguousarray(x))
    def rms(x):
        z=x.clone();z[:,0]=0
        return z/torch.sqrt((z*z).sum(-1,keepdim=True)/768+1e-5)
    x=tensor(head['embedding'][ids]+head['position'][:len(ids)])
    mask=torch.tril(torch.ones((len(ids),len(ids)),dtype=torch.bool));hidden=[]
    for p in params:
        l=rms(x);qkv=l@tensor(p['wq'])+tensor(p['bq'])
        q,k,v=[qkv[:,j*768:(j+1)*768].reshape(len(ids),12,64).transpose(0,1) for j in range(3)]
        score=(q@k.transpose(-1,-2))/8
        prob=torch.softmax(score.masked_fill(~mask,-float('inf')),-1)
        context=(prob@v).transpose(0,1).reshape(len(ids),768)
        shared=x+context@tensor(p['wo'])+tensor(p['bo'])
        fc=rms(shared)@tensor(p['wf'])+tensor(p['bf'])
        gelu=.5*fc*(1+torch.tanh(math.sqrt(2/math.pi)*(fc+.044715*fc**3)))
        x=shared+gelu@tensor(p['wp'])+tensor(p['bp']);hidden.append(x.numpy().copy())
    l=rms(x)[-1:]
    fused=(l@tensor(head['fused_weight'])+tensor(head['fused_bias']))[0].numpy()
    tied=((l@tensor(head['tied_transform'])+tensor(head['tied_bias']))@tensor(head['embedding']).T)[0].numpy()
    return hidden,fused,tied


def numeric_bound_rows(params,head):
    """Conditional exact Python integer bounds from actual encoded static arrays."""
    rows=[];lb=math.ceil(SCALE_NUMERATOR/4096)
    def linear(w,b,input_bound,bias_multiplier):
        # all sums use Python integers; no sample extrema substitute a contract.
        w=np.asarray(w);col=[sum(abs(int(v)) for v in w[:,i]) for i in range(w.shape[1])]
        bounds=[input_bound*v+abs(int(b[i]))*bias_multiplier for i,v in enumerate(col)]
        return max(bounds),max(col),max(abs(int(v)) for v in w.ravel())*input_bound
    for i,p in enumerate(params):
        qb,ql1,qp=linear(p['wq'],p['bq'],lb,4096)
        fc,fl1,fp=linear(p['wf'],p['bf'],lb,4096)
        # Section-specific Q/K/V bounds, rather than treating every column alike.
        qs=[linear(p['wq'][:,j*768:(j+1)*768],p['bq'][j*768:(j+1)*768],lb,4096)[0] for j in range(3)]
        score=64*qs[0]*qs[1]
        context=qs[2]*32768  # conditional on retained probability nonnegative sum<=32768
        op,ol1,opterm=linear(p['wo'],p['bo'],context,1)
        grid=(fc+2048)//4096
        # Existing correction table is nonpositive with max magnitude<=2^14;
        # max(|4 max(grid,0)+table|)<=4*grid+2^14 is deliberately conservative.
        gelu=4*grid+(1<<14)
        projection,pl1,pt=linear(p['wp'],p['bp'],gelu,16384)
        rows.append(dict(layer=i,normalized_abs_bound=lb,q_bound=qs[0],k_bound=qs[1],v_bound=qs[2],
            score_bound=score,context_bound=context,attention_projection_bound=op,
            fc_bound=fc,gelu_bound=gelu,mlp_projection_bound=projection,
            qkv_max_column_l1=ql1,fc_max_column_l1=fl1,attention_max_column_l1=ol1,mlp_max_column_l1=pl1,
            qkv_single_product=qp,fc_single_product=fp,attention_single_product=opterm,mlp_single_product=pt,
            centered_field_limit=c.CENTER,score_fits_center=score<=c.CENTER,projection_fits_center=op<=c.CENTER,
            residual_by_input_width={str(b):dict(aligned_skip=2**(b-1)*2**39,
                sum_bound=2**(b-1)*2**39+op,with_offset_bound=2**(b-1)*2**39+op+2**38,
                fits_center=2**(b-1)*2**39+op+2**38<=c.CENTER) for b in [21,22,23,24,25]}))
    return rows


def main():
    a=argparse.ArgumentParser();a.add_argument('--snapshot',type=Path,required=True)
    a.add_argument('--census',type=Path,required=True);a.add_argument('--inverse',type=Path,required=True)
    a.add_argument('--exp-table',type=Path,required=True);a.add_argument('--gelu-table',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True);a.add_argument('--only',default='');args=a.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    assert c.sha(args.snapshot/'model.safetensors')==c.WEIGHTS_SHA
    import torch
    from transformers import GPT2Model
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    model=GPT2Model.from_pretrained(str(args.snapshot),local_files_only=True,trust_remote_code=False,
        use_safetensors=True,attn_implementation='eager',dtype=torch.float32).eval()
    assert model.config.layer_norm_epsilon==1e-5 and model.config.activation_function=='gelu_new'
    state=model.state_dict();pairs=[fused_parameters(state,i) for i in range(12)]
    fp=[p[0] for p in pairs];ip=[p[1] for p in pairs];hi,hf=head_parameters(state)
    import copy
    model64=copy.deepcopy(model).double()
    exp=np.fromfile(args.exp_table,dtype='<i8');gt=np.fromfile(args.gelu_table,dtype='<i8')
    assert len(exp)==196609 and len(gt)==20481 and np.min(gt)>=-(1<<14) and np.max(gt)<=0
    original_ln=c.layer_norm;c.layer_norm=zero_rms
    capacity=numeric_bound_rows(ip,hi)
    (args.out/'static-capacity.json').write_text(json.dumps(capacity,indent=2)+'\n')
    shapes={k:dict(shape=list(v.shape),elements=v.size,bytes=v.nbytes,sha256=hashlib.sha256(v.astype('<i8').tobytes()).hexdigest()) for k,v in hi.items()}
    (args.out/'head-storage.json').write_text(json.dumps(dict(arrays=shapes,
        fused_extra_bytes=hi['fused_weight'].nbytes+hi['fused_bias'].nbytes,
        tied_extra_bytes=hi['tied_transform'].nbytes+hi['tied_bias'].nbytes,
        shared_embedding_head_same_array=True,encoding='originalfloat fusion then one nearest-even encoding'),indent=2)+'\n')
    results=[]
    for case in sorted(args.census.iterdir()):
        if not (case/'tokens.npy').exists() or (args.only and case.name not in args.only.split(',')):continue
        out=args.out/case.name;out.mkdir(exist_ok=True)
        if (out/'summary.json').exists():raise RuntimeError('refuse to reuse unverified output '+str(out))
        start=time.monotonic();ids=np.load(case/'tokens.npy').tolist()
        native,_,flogits=c.capture(model,ids)
        assert np.array_equal(flogits,np.load(case/'logits-fp32.npy')),'historical FP32 pin mismatch'
        n64,_,log64=c.capture(model64,ids)
        fh,fl,tl=fp_run(ids,fp,hf)
        equivalent=[]
        for i,h in enumerate(fh):
            expected=rotate(n64[i]['block.output'].reshape(h.shape))
            diff=errors(h-expected);equivalent.append(dict(layer=i,**diff))
            np.testing.assert_allclose(h,expected,rtol=1e-10,atol=1e-8)
        np.testing.assert_allclose(fl,log64,rtol=1e-10,atol=1e-8)
        np.testing.assert_allclose(tl,log64,rtol=1e-10,atol=1e-8)
        floating=dict(layer_equivalence=equivalent,fused_vs_native64=summary(fl,log64),
            tied_vs_native64=summary(tl,log64),native64_vs_fp32=summary(log64,flogits),
            tolerance=dict(atol=1e-8,rtol=1e-10,dtype='float64'))
        del n64,fh
        x=c.add(hi['embedding'][ids],hi['position'][:len(ids)]);obs=c.Observer(case.name,out)
        layers=[]
        for i,p in enumerate(ip):
            obs.layer=i;x,stages=c.block(x,p,exp,gt,obs)
            expected=rotate(native[i]['block.output'].reshape(x.shape))
            entry=dict(layer=i,hidden_error_same_rotated_basis=errors(x.astype(float)/4096-expected))
            for label,input_name,stagekey in [('ln1','ln1.input','input'),('ln2','ln2.input','shared')]:
                actual=native[i][input_name].reshape(x.shape).astype(np.float64)
                norm=(actual-actual.mean(-1,keepdims=True))/np.sqrt(actual.var(-1,keepdims=True)+1e-5)
                normalized=zero_rms(stages[stagekey])
                entry[label+'_normalized_error_same_rotated_basis']=errors(normalized.astype(float)/4096-rotate(norm))
                entry[label+'_input_error_same_rotated_basis']=errors(stages[stagekey].astype(float)/4096-rotate(actual))
            valid=np.tril_indices(len(ids))
            pp=stages['probability'][:,valid[0],valid[1]].astype(float)/32768
            rp=native[i]['probability'].reshape(12,len(ids),len(ids))[:,valid[0],valid[1]]
            entry['attention_probability_error_active']=errors(pp-rp)
            entry['attention_max_row_l1']=float(np.max(np.sum(np.abs(stages['probability'].astype(float)/32768-native[i]['probability'][0]),axis=-1)))
            entry['attention_probability_max_row_sum_deviation']=float(np.max(np.abs(stages['probability'].sum(-1)/32768-1)))
            layers.append(entry);np.save(out/f'hidden-{i}.npy',x)
            print(case.name,'layer',i,'bits',c.bits(int(x.min()),int(x.max())),'seconds',round(time.monotonic()-start,3),flush=True)
            del stages;native[i].clear()
        obs.layer=12;l=zero_rms(x,label='final_ln',observe=obs)
        fused,tied,affine=integer_heads(l,hi);obs('final_tied_affine',affine,12)
        old=np.load(case/'logits-q24.npy').astype(float)/(1<<24)
        inv=np.load(args.inverse/case.name/'logits-q24.npy').astype(float)/(1<<24)
        outputs={'original18':old,'inverse19':inv,'fused20':fused.astype(float)/(1<<24),'tied20':tied.astype(float)/(1<<24)}
        result=dict(case=case.name,length=len(ids),floating=floating,layers=layers,
            logits={k:summary(v,flogits) for k,v in outputs.items()},
            fused_vs_tied=summary(outputs['fused20'],outputs['tied20']),seconds=time.monotonic()-start)
        np.save(out/'logits-fused-q24.npy',fused);np.save(out/'logits-tied-q24.npy',tied)
        obs.save();(out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');results.append(result)
    sources=[Path(__file__),Path(__file__).with_name('no_inverse.py'),Path(__file__).with_name('metrics.py'),
        ROOT/'research/common/numeric.py',ROOT/'research/step4218-numeric-census/census.py',ROOT/'research/step4219-numeric/rotation.py']
    manifest=dict(checkpoint=args.snapshot.name,weights_sha256=c.WEIGHTS_SHA,
        source_files={str(p.relative_to(ROOT)):c.sha(p) for p in sources},
        fixture_files={str(p):c.sha(p) for p in [args.exp_table,args.gelu_table]},compute_threads=1,
        mode='no inverse in candidate computation; zero-channel Scheme A RMS + originalfloat fused weights',
        final_bias_fraction_bits=24,block_fused_bias_fraction_bits=12,epsilon_encoded=EPSILON,scale_numerator=SCALE_NUMERATOR,
        cases=[r['case'] for r in results])
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('complete',len(results),flush=True)
if __name__=='__main__':main()
