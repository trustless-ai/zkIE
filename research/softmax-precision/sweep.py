#!/usr/bin/env python3
"""Offline fixed-point softmax simulation on same-forward native X, P, V."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
import argparse,csv,hashlib,importlib.util,json,math
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--calibration',type=Path,required=True);p.add_argument('--validation',type=Path,required=True);p.add_argument('--frozen',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(exist_ok=False)
spec=importlib.util.spec_from_file_location('old_analyze',Path(__file__).resolve().parent.parent/'gpt2-calibration'/'analyze.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
config=json.loads(a.frozen.read_text()); frozen_hash=hashlib.sha256(a.frozen.read_bytes()).hexdigest(); manifests={k:json.loads((root/'manifest.json').read_text()) for k,root in [('calibration',a.calibration),('validation',a.validation)]}; roots={'calibration':a.calibration,'validation':a.validation}
cal={tuple(c['tokens']) for c in manifests['calibration']['cases'] if c['split']=='calibration'}; val={tuple(c['tokens']) for c in manifests['validation']['cases'] if c['split']=='validation'};assert not cal&val and len(cal)==len(val)==75
# Validate disjointness from ALL examples of previous pilot and previous held-out data.
prior={tuple(c['tokens']) for c in manifests['calibration']['cases']}; assert not prior&val
# Bin absolute output errors; threshold edges are powers of two; 0 is separate.
edges=np.exp2(np.arange(-55,3,dtype=np.float64)); magnitude_edges=np.r_[0.,np.exp2(np.arange(-45,11,dtype=np.float64)),np.inf]; global_data={}; max_examples={}; raw_csv=a.out/'case-heads.csv'
fields=['split','case','length','layer','head','config','valid_count','input_exact','input_tail_count','input_tail_abs_max','tail_error_sum','nontail_error_sum','output_match','abs_sum','abs_max','abs_p50','abs_p95','abs_p99','abs_p999','prequant_abs_sum','prequant_abs_max','prequant_row_sum_abs_sum','prequant_row_sum_abs_max','renorm_abs_sum','renorm_abs_max','renorm_row_sum_abs_sum','renorm_row_sum_abs_max','renorm_output_match','row_l1_sum','row_l1_max','row_sum_abs_sum','row_sum_abs_max','row_sum_exact_count','lut_relation_float64_equal_count','rows','renorm_invalid_rows','renorm_row_l1_sum','attn_abs_sum','attn_abs_max','attn_values','out_of_table','quantized_zero_count']
def quant(x,b): return np.ldexp(np.rint(np.ldexp(x,b)),-b)
def report_hist(y):
 return {'zeros':int(np.sum(y==0)),'edges':edges.tolist(),'bins':np.histogram(y,bins=np.r_[0.,edges,np.inf])[0].astype(np.int64).tolist()}
def calc(x,pnative,V,mask,fb,bits,domain):
 n=x.shape[-1]; valid=np.broadcast_to(mask,x.shape); xraw=x.astype(np.float64); v=xraw[valid]; ref=pnative.astype(np.float64)
 if bits is None: xq=xraw; bx=None
 else: bx=bits['x']; xq=quant(xraw,bx)
 # Mask is explicit, not a floating-point fixed-point input.
 xq=np.where(valid,xq,-np.inf); mx=np.max(xq,axis=-1,keepdims=True); C=mx+np.log(np.sum(np.exp(xq-mx),axis=-1,keepdims=True)); Cq=C if bits is None else quant(C,bits['c']); z=xq-Cq; zv=z[valid]
 if bits is None: zin=zv; vexp=np.exp(zin); after=vexp
 else: zin=quant(zv,bits['lut_in']);vexp=np.exp(zin);after=quant(vexp,bits['lut_out'])
 oob=(zin<domain[0])|(zin>domain[1]); pre=np.zeros_like(ref);pre[valid]=after
 out=pre if bits is None else quant(pre,bits['out']); target=ref if bits is None else quant(ref,bits['out']); err=np.abs(out-ref); e=err[valid]; preerr=np.abs(pre-ref)[valid]; pre_sum=pre.sum(axis=-1); outs=out.sum(axis=-1)
 # Normalization is separately reported; it is not a substitute for the raw relation.
 den=pre.sum(axis=-1,keepdims=True); ok=den!=0; norm=np.divide(pre,den,out=np.zeros_like(pre),where=ok); normout=norm if bits is None else quant(norm,bits['out']);
 # float64 products isolate impact of changed probabilities; same-run native V is unchanged.
 delta=np.matmul(out-ref,V.astype(np.float64)); ad=np.abs(delta); tail=np.zeros(fb.shape,dtype=bool) if bx is None else fb>bx
 return {'valid':valid,'xraw':v,'input_exact':(xq[valid]==v),'tail':tail,'output_match':(out[valid]==target[valid]),'err':e,'preerr':preerr,'full_err':err,'pre':pre,'out':out,'target':target,'out_sum':outs,'pre_sum':pre_sum,'normout':normout,'ok':ok[...,0],'attn':ad,'oob':oob,'zin':zin,'relation':(after==np.exp(zv)),'C':C,'Cq':Cq,'vexp':vexp}
with raw_csv.open('w',newline='') as f:
 writer=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');writer.writeheader()
 for split in ['calibration','validation']:
  for case in manifests[split]['cases']:
   if case['split']!=split:continue
   path=roots[split]/case['path']; assert hashlib.sha256(path.read_bytes()).hexdigest()==case['sha256'];n=case['length']; mask=np.tril(np.ones((n,n),bool))
   with np.load(path) as d:
    for l in range(2):
     x=d[f'layer{l}.softmax.input']; prob=d[f'layer{l}.softmax.output']; V=d[f'layer{l}.attn.c_attn.v'].reshape(1,n,12,64).transpose(0,2,1,3)
     assert np.isfinite(x[...,mask]).all() and np.isfinite(prob).all(); assert np.all(prob[...,~mask]==0)
     # Per-head processing keeps exact row and head provenance while bounding memory.
     for h in range(12):
      xh=x[:,h:h+1]; ph=prob[:,h:h+1]; vh=V[:,h:h+1]; fbits=mod.frac_bits(xh[...,mask]).reshape(-1)
      for cfg in config['configurations']:
       bits=cfg['bits']; r=calc(xh,ph,vh,mask,fbits,bits,config['table_domain']); e=r['err']; row_l1=r['full_err'].sum(axis=-1); sumerr=np.abs(r['out_sum']-1.); nr=np.abs(r['normout']-ph).sum(axis=-1); ok=r['ok']; att=r['attn']; t=r['tail']; nontail=~t
       row={'split':split,'case':case['name'],'length':n,'layer':l,'head':h,'config':cfg['id'],'valid_count':len(e),'input_exact':int(r['input_exact'].sum()),'input_tail_count':int(t.sum()),'input_tail_abs_max':float(np.abs(r['xraw'][t]).max()) if np.any(t) else 0.,'tail_error_sum':float(e[t].sum()),'nontail_error_sum':float(e[nontail].sum()),'output_match':int(r['output_match'].sum()),'abs_sum':float(e.sum()),'abs_max':float(e.max()),'abs_p50':float(np.quantile(e,.5)),'abs_p95':float(np.quantile(e,.95)),'abs_p99':float(np.quantile(e,.99)),'abs_p999':float(np.quantile(e,.999)),'prequant_abs_sum':float(r['preerr'].sum()),'prequant_abs_max':float(r['preerr'].max()),'prequant_row_sum_abs_sum':float(np.abs(r['pre_sum']-1).sum()),'prequant_row_sum_abs_max':float(np.abs(r['pre_sum']-1).max()),'renorm_abs_sum':float(np.abs(r['normout']-ph)[r['valid']].sum()),'renorm_abs_max':float(np.abs(r['normout']-ph)[r['valid']].max()),'renorm_row_sum_abs_sum':float(np.abs(r['normout'].sum(axis=-1)-1).sum()),'renorm_row_sum_abs_max':float(np.abs(r['normout'].sum(axis=-1)-1).max()),'renorm_output_match':int((r['normout'][r['valid']]==r['target'][r['valid']]).sum()),'row_l1_sum':float(row_l1.sum()),'row_l1_max':float(row_l1.max()),'row_sum_abs_sum':float(sumerr.sum()),'row_sum_abs_max':float(sumerr.max()),'row_sum_exact_count':int((r['out_sum']==1).sum()),'lut_relation_float64_equal_count':int(r['relation'].sum()),'rows':n,'renorm_invalid_rows':int((~ok).sum()),'renorm_row_l1_sum':float(nr[ok].sum()),'attn_abs_sum':float(att.sum()),'attn_abs_max':float(att.max()),'attn_values':int(att.size),'out_of_table':int(r['oob'].sum()),'quantized_zero_count':int((r['out'][r['valid']]==0).sum())};writer.writerow(row)
       key=f'{split}|{l}|{cfg["id"]}'; g=global_data.setdefault(key,{'count':0,'zero_errors':0,'error_hist':[0]*(len(edges)+1),'max_error':0.,'max_input_abs':0.,'max_c_abs':0.,'max_lut_arg_abs':0.,'max_exp':0.,'tail_magnitude_counts':[0]*(len(magnitude_edges)-1),'tail_error_by_magnitude':[0.]*(len(magnitude_edges)-1)})
       g['tail_magnitude_counts']=(np.asarray(g['tail_magnitude_counts'],dtype=np.int64)+np.histogram(np.abs(r['xraw'][t]),bins=magnitude_edges)[0]).tolist();g['tail_error_by_magnitude']=(np.asarray(g['tail_error_by_magnitude'],dtype=np.float64)+np.histogram(np.abs(r['xraw'][t]),bins=magnitude_edges,weights=e[t])[0]).tolist();g['count']+=len(e);g['zero_errors']+=int((e==0).sum());g['error_hist']=(np.asarray(g['error_hist'],dtype=np.int64)+np.histogram(e,bins=np.r_[0.,edges,np.inf])[0]).tolist();g['max_error']=max(g['max_error'],float(e.max()));g['max_input_abs']=max(g['max_input_abs'],float(np.abs(r['xraw']).max()));g['max_c_abs']=max(g['max_c_abs'],float(np.abs(r['Cq']).max()));g['max_lut_arg_abs']=max(g['max_lut_arg_abs'],float(np.abs(r['zin']).max()));g['max_exp']=max(g['max_exp'],float(r['vexp'].max()))
       if key not in max_examples or float(e.max())>max_examples[key]['abs_error']:
        idx=int(np.argmax(e)); coords=np.argwhere(r['valid'])[idx];max_examples[key]={'case':case['name'],'head':h,'coordinate':[int(t) for t in coords],'input':float(r['xraw'][idx]),'required_input_bits':int(fbits[idx]),'native_probability':float(ph[r['valid']][idx]),'output':float(r['out'][r['valid']][idx]),'abs_error':float(e[idx])}
   print(split,case['name'],flush=True)
(a.out/'histograms.json').write_text(json.dumps({'error_edges':edges.tolist(),'tail_magnitude_finite_edges':magnitude_edges[1:-1].tolist(),'data':global_data},indent=2)+'\n');(a.out/'worst-samples.json').write_text(json.dumps(max_examples,indent=2)+'\n');(a.out/'provenance.json').write_text(json.dumps({'frozen_sha256':frozen_hash,'calibration_manifest_sha256':hashlib.sha256((a.calibration/'manifest.json').read_bytes()).hexdigest(),'validation_manifest_sha256':hashlib.sha256((a.validation/'manifest.json').read_bytes()).hexdigest(),'configuration_count':len(config['configurations']),'rounding':'nearest ties to even','original_mask':'separate causal triangular boolean, no valid entry discarded','softmax':'C=logsumexp(quantized X), RNE C; Exp evaluated numerically on quantized LUT input; rounded LUT output and output','goldilocks':'numeric estimate only; no cryptographic proof','attention':'offline float64 (candidate probability - same-forward native probability) @ same-forward V','table':'Exp on quantized input emulates table; no table constructed in this sweep; out-of-domain counted but direct exp used for numerical diagnostics','validation':'new seed 97831 and new text, no exact sequence overlaps with prior entire dataset'},indent=2)+'\n')
