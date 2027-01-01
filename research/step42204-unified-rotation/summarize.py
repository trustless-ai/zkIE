"""Small review tables from exact aggregate CSVs; no inference."""
from rotation import *
from common.dataset import dump
import csv,json,argparse

def read(path):
    with path.open() as f:return list(csv.DictReader(f))

def yes(x):return str(x).lower()=='true'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--results',type=Path,required=True);a=ap.parse_args();r=a.results
    ranges=read(r/'ranges.csv');channels=read(r/'channels.csv');audits=read(r/'audits.csv');stat=read(r/'producer-static.csv');contracts=read(r/'case-contracts.csv')
    out={}
    for mode in MODES:
        rr=[x for x in ranges if x['mode']==mode];aa=[x for x in audits if x['mode']==mode];cc=[x for x in channels if x['mode']==mode];ss=[x for x in stat if x['mode']==mode]
        stages={}
        for name in ['input','shared','output','q','k','v','score','attention_projection','fc','gelu','projection','final_tied_affine']:
            q=[x for x in rr if x['stage']==name]
            stages[name]=dict(bits=max(int(x['bits']) for x in q),maxabs=max(int(x['maxabs']) for x in q),center_fail_case_layer_count=sum(int(x['center_fail_cases']) for x in q))
        failures={}
        for kind in 'qkv':
            bad=[x for x in cc if x['kind']==kind and int(x['exceed_cases'])]
            bad_cases=[x for x in contracts if x['mode']==mode and not yes(x[kind+'_fits'])]
            failures[kind]=dict(distinct_cases=len(set(x['case'] for x in bad_cases)),case_layers=len(bad_cases),case_layer_channel_count=sum(int(x['exceed_cases']) for x in bad),distinct_layer_head_channels=len(set((x['layer'],x['head'],x['channel']) for x in bad)),layers=sorted(set(int(x['layer']) for x in bad)))
        audit={key:sum(not yes(x[key]) for x in aa) for key in ['score_fits_natural','c_fits','delta_nonpositive','masked_sentinel_zero_index','causal_zero']}
        audit['normalization_tolerance_failures']=sum(int(x['row_sum_deviation'])>int(x['row_tolerance']) for x in aa)
        static={key:sum(not yes(x[key]) for x in ss) for key in ['q_target_sufficient','k_target_sufficient','v_target_sufficient','score_natural_sufficient','attention_center_sufficient','mlp_center_sufficient','rescale_61_guard','ln1_radicand_center_sufficient','ln2_radicand_center_sufficient','next_signed21_sufficient','next_signed22_sufficient','ln1_positive_B_sufficient','ln2_positive_B_sufficient']} if ss else None
        scale=[x for x in rr if x['stage'].endswith('.scale')]
        out[mode]=dict(observed=stages,min_scale_B=min(int(x['min']) for x in scale),qkv_violations=failures,audit_failures=audit,static_failed_rows_out_of_48=static)
    dump(r/'review-summary.json',out)
if __name__=='__main__':main()
