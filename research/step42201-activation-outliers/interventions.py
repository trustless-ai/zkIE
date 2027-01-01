"""Original FP32 logit lens and explicitly labelled downstream interventions."""
from shared import *
from analyze import csvwrite
import argparse

def main():
    p=argparse.ArgumentParser();p.add_argument('--snapshot',type=Path,required=True);p.add_argument('--cases',type=Path,required=True);p.add_argument('--traces',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    import torch
    from transformers import GPT2Model,AutoTokenizer
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    assert sha(a.snapshot/'model.safetensors')==c.WEIGHTS_SHA
    model=GPT2Model.from_pretrained(str(a.snapshot),local_files_only=True,trust_remote_code=False,use_safetensors=True,attn_implementation='eager',dtype=torch.float32).eval();tok=AutoTokenizer.from_pretrained(str(a.snapshot),local_files_only=True)
    w=model.wte.weight.detach().numpy();rows=[]
    for ch in CHANNELS+CONTROLS:
        for side,order in [('negative',np.argsort(w[:,ch])),('positive',np.argsort(-w[:,ch]))]:
            for rank,i in enumerate(order[:10]):rows.append(dict(channel=ch,side=side,rank=rank+1,token_id=int(i),decode=tok.decode([int(i)]),fp32_weight=float(w[i,ch]),q12_weight=int(np.rint(float(w[i,ch])*4096))))
    csvwrite(a.out/'wte-extremes.csv',rows)
    cases=json.loads(a.cases.read_text());selected=[v for v in cases if v['kind']=='base' and v['name'].endswith(('-002','-005'))]
    results=[]
    def record(kind,case,layer,pos,ch,scale,reference,candidate,output_position):
        r=metrics.summary(candidate,reference);r['topk_overlap']=json.dumps(r['topk_overlap'],sort_keys=True)
        results.append(dict(kind=kind,case=case['name'],group=case['group'],layer=layer,intervention_position=pos,channel=ch,scale=scale,output_position=output_position,top1_candidate_decode=tok.decode([r['top1_candidate']]),top1_reference_decode=tok.decode([r['top1_reference']]),**r))
    with torch.no_grad():
        for case in selected:
            hidden=np.load(a.traces/case['name']/'hidden-fp32.npy');ids=torch.tensor([case['tokens']]);base=model(ids,use_cache=False).last_hidden_state
            base_logits=np.stack([(base[0,pos]@model.wte.weight.T).numpy() for pos in [0,-1]]);saved=np.load(a.traces/case['name']/'logits-fp32.npy');np.testing.assert_array_equal(base_logits[1],saved)
            for layer in [2,11]:
                for pos in [0,len(case['tokens'])-1]:
                    h=torch.from_numpy(hidden[layer,pos].copy());ref=(model.ln_f(h)@model.wte.weight.T).numpy()
                    for ch in CHANNELS+CONTROLS:
                        for scale in [0.,.5]:
                            changed=h.clone();changed[ch]*=scale;candidate=(model.ln_f(changed)@model.wte.weight.T).numpy()
                            record('lens_only',case,layer,pos,ch,scale,ref,candidate,pos)
            for pos in [0,len(case['tokens'])-1]:
                for ch in CHANNELS+CONTROLS:
                    for scale in [0.,.5]:
                        def hook(module,args,output):
                            v=output[0] if isinstance(output,tuple) else output
                            z=v.clone();z[0,pos,ch]*=scale
                            return (z,)+output[1:] if isinstance(output,tuple) else z
                        handle=model.h[2].register_forward_hook(hook)
                        try:y=model(ids,use_cache=False).last_hidden_state;logits=np.stack([(y[0,pos]@model.wte.weight.T).numpy() for pos in [0,-1]])
                        finally:handle.remove()
                        for n,outpos in enumerate([0,len(case['tokens'])-1]):record('causal_downstream_fp32',case,2,pos,ch,scale,base_logits[n],logits[n],outpos)
                        if pos!=0:np.testing.assert_array_equal(logits[0],base_logits[0])
            print('interventions',case['name'],flush=True)
    csvwrite(a.out/'interventions.csv',results);dump(a.out/'intervention-scope.json',dict(cases=[v['name'] for v in selected],rows=len(results),stage='after zero-index block2 residual2; lens additionally block11 residual2',model='original unrotated native FP32',integer_ablation=False,control_channels=CONTROLS,special_channels=CHANNELS,weights_sha256=c.WEIGHTS_SHA))
if __name__=='__main__':main()
