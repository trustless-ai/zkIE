"""Completed-evidence review only: no calibration or inference decisions."""
import sys,csv,json,argparse,hashlib,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from common.gpt2 import bits,sha
from common.dataset import dump,token_sha
from capacity import write

def read(path):return list(csv.DictReader(Path(path).open()))
def yes(v):return str(v).lower()=='true'
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--evidence',type=Path,required=True);a=ap.parse_args();e=a.evidence
    assert (e/'analysis.complete').exists()
    ranges=read(e/'aggregate/tensor-ranges.csv');static=read(e/'capacity/static.csv');rs=read(e/'capacity/rescale.csv');norm=read(e/'capacity/normalizer.csv');sp=read(e/'capacity/ports.csv')
    cfg=json.loads((e/'configs/config.json').read_text());ports=[];enc=[];review={}
    for l in cfg['layers']:
        p=dict(np.load(e/'configs'/f"{l['mode']}-{l['layer']}.npz"))
        for j,kind in enumerate('qkv'):
            info=l['ports'][j];rr=[r for r in ranges if r['mode']==l['mode'] and int(r['layer'])==l['layer'] and r['stage']==kind];w=p[f'wq{j}'];b=p[f'bq{j}']
            ports.append(dict(mode=l['mode'],layer=l['layer'],kind=kind,weight_fraction_bits=info['weight_fraction_bits'],weight_min=int(w.min()),weight_max=int(w.max()),weight_signed_bits=bits(w.min(),w.max()),bias_fraction_bits=info['fraction_bits'],bias_signed_bits=bits(b.min(),b.max()),output_fraction_bits=info['fraction_bits'],actual_signed_bits=max(int(r['bits']) for r in rr),min=min(int(r['min']) for r in rr),max=max(int(r['max']) for r in rr),outside_elements=sum(int(r['outside_elements']) for r in rr)))
        for key,x in p.items():
            if x.ndim:enc.append(dict(mode=l['mode'],layer=l['layer'],parameter=key,shape=str(list(x.shape)),min=int(x.min()),max=int(x.max()),bits=bits(x.min(),x.max()),sha256=hashlib.sha256(x.astype('<i8').tobytes()).hexdigest()))
    for mode in ('r1','r1r2','r1r2r3'):
        rr=[r for r in ranges if r['mode']==mode];ss=[r for r in static if r['mode']==mode];nn=[r for r in norm if r['mode']==mode];res=[r for r in rs if r['mode']==mode];pp=[r for r in sp if r['mode']==mode]
        stages={}
        for stage in ('input','shared','output','q','k','v','score','attention_projection','old_promoted_residual','fc','gelu','projection','final_tied_affine'):
            q=[r for r in rr if r['stage']==stage];stages[stage]=dict(bits=max(int(r['bits']) for r in q),beyond_center_case_layers=sum(int(r['beyond_center_cases']) for r in q),outside_signed22=sum(int(r['outside_signed22']) for r in q))
        review[mode]=dict(observed=stages,q24_ports=sum(p['output_fraction_bits']==24 for p in ports if p['mode']==mode),min_reciprocal=min(int(r['min']) for r in rr if r['stage'].endswith('.scale')),static_failed_rows_out_of48={k:sum(not yes(r[k]) for r in ss) for k in ('score_natural_sufficient','score_centered','projection_accum_centered','mlp_centered','output_signed22_sufficient')},normalizer_failed_rows_out_of96={k:sum(not yes(r[k]) for r in nn) for k in ('radicand_centered','reciprocal_positive_sufficient','signed22_producer_sufficient')},rescale_failures_by_stage={st:{k:sum(not yes(r[k]) for r in res if r['stage']==st) for k in ('guard61','core_range_width','centered_endpoints','centered_difference','linked_source','source_within_reconstructed','source_plus_offset_centered')} for st in ('attention','mlp')},qkv_static_failed_channels={k:sum(not yes(r['target_sufficient']) for r in pp if r['kind']==k) for k in 'qkv'})
    write(e/'aggregate/port-evaluation.csv',ports);write(e/'aggregate/encoded-parameters.csv',enc);dump(e/'aggregate/review-summary.json',review)
    cases=json.loads((e/'fixtures/cases.json').read_text());pairs=[];duplicates=[]
    for i,c in enumerate(cases):
        for j in range(i):
            b=cases[j]
            if c['tokens']==b['tokens']:duplicates.append([c['name'],b['name']])
            if c['split']=='calibration' and b['split']=='calibration' or c['split']!='calibration' and b['split']!='calibration':continue
            if i<429 and j<429:continue
            n=min(len(c['tokens']),len(b['tokens']))
            if n>=8 and c['tokens'][:n]==b['tokens'][:n]:pairs.append([c['name'],b['name'],n])
    assert not duplicates and not pairs
    dm=json.loads((e/'fixtures/dataset-manifest.json').read_text())
    dump(e/'aggregate/dataset-summary.json',dict(total=len(cases),original_preserved=dm['old_preserved'],whole_sequence_duplicates=duplicates,new_cross_partition_full_shorter_prefix_min8=pairs,split_counts=dict(collections.Counter(c['split'] for c in cases)),length_counts=dict(collections.Counter(len(c['tokens']) for c in cases)),effective_tokens=sum(len(c['tokens']) for c in cases),manifest_sha=sha(e/'fixtures/dataset-manifest.json'),notes='synthetic genres share templates; absence of exact token duplicates is not semantic/distribution independence'))
    dump(e/'aggregate/semantic-config.json',{k:([{kk:vv for kk,vv in l.items() if kk!='seconds'} for l in v] if k=='layers' else v) for k,v in cfg.items()})
if __name__=='__main__':main()
