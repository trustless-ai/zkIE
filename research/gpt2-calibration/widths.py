#!/usr/bin/env python3
"""Per-split tensor-wide integer, fractional and total signed widths."""
import argparse,csv,json,math
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('analysis',type=Path);a=p.parse_args().analysis
s=json.loads((a/'statistics.json').read_text())
with (a/'widths.csv').open('w',newline='') as f:
 w=csv.writer(f,lineterminator="\n");w.writerow(['split','node','fraction_bits','magnitude_integer_bits','sign_bits','conservative_total_signed_bits','fits_centered_goldilocks','scope'])
 for split,nodes in s.items():
  for node,z in sorted(nodes.items()):
   if not z['frac_summary']:continue
   b=z['frac_summary']['max']; maxabs=max(abs(z['min']),abs(z['max'])); scaled=math.ceil(math.ldexp(maxabs,b)); bits=max(1,scaled.bit_length()+1); integer=max(0,bits-b-1)
   w.writerow([split,node,b,integer,1,bits,scaled<(2**64-2**32+1)//2,'observed finite tensor values; mask separate; negative zero not preserved'])
