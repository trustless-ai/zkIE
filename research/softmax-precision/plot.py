#!/usr/bin/env python3
"""Generate labelled static SVG curves without optional plotting dependencies."""
import argparse,html,json,math
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('frozen',type=Path);a=p.parse_args();rows=json.loads((a.out/'summary.json').read_text());cfg=json.loads(a.frozen.read_text());levels=cfg['levels'];colors=['#176b87','#db5a26'];labels=['Layer 0','Layer 1']
def panel(filename,title,series,kind,ylabel):
 w,h=1000,520; left,right,top,bottom=90,940,65,425
 points=[(x,y) for _,_,vec in series for x,y in vec if math.isfinite(y) and (kind!='log' or y>0)];ys=[(math.log10(y) if kind=='log' else y) for x,y in points];ymin=min(ys);ymax=max(ys);ymin=min(ymin,0) if kind=='linear' else math.floor(ymin);ymax=max(ymax,1) if kind=='linear' else math.ceil(ymax);ymax=max(ymax,ymin+1);xmin=min(levels);xmax=max(levels)
 X=lambda x:left+(x-xmin)*(right-left)/(xmax-xmin);Y=lambda y:bottom-((math.log10(y) if kind=='log' else y)-ymin)*(bottom-top)/(ymax-ymin)
 s=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}">','<rect width="100%" height="100%" fill="white"/>',f'<text x="{left}" y="28" font-family="sans-serif" font-size="18">{html.escape(title)}</text>',f'<path d="M{left} {top} V{bottom} H{right}" fill="none" stroke="black"/>',f'<text x="{left}" y="495" font-family="sans-serif" font-size="13">fractional bits (frozen calibration-derived grid)</text>',f'<text x="{left}" y="50" font-family="sans-serif" font-size="12">{html.escape(ylabel)}</text>']
 for i in range(6):
  y=ymin+(ymax-ymin)*i/5;py=bottom-i*(bottom-top)/5;label=f'10^{y:.1f}' if kind=='log' else f'{y:.2f}';s.append(f'<text x="5" y="{py+4:.1f}" font-size="11">{label}</text><path d="M{left} {py:.1f} H{right}" stroke="#ddd"/>')
 for b in levels:s.append(f'<text x="{X(b)-7:.1f}" y="{bottom+19}" font-size="11">{b}</text>')
 for idx,(label,color,vec) in enumerate(series):
  pp=' '.join(f'{X(x):.1f},{Y(y):.1f}' for x,y in vec if math.isfinite(y) and (kind!='log' or y>0));s.append(f'<polyline points="{pp}" fill="none" stroke="{color}" stroke-width="2"/>')
  for x,y in vec:
   if math.isfinite(y) and (kind!='log' or y>0):s.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="3" fill="{color}"/>')
  s.append(f'<text x="{left+(idx%4)*205}" y="{462+(idx//4)*16}" fill="{color}" font-size="12">{html.escape(label)}</text>')
 s.append('</svg>');(a.out/filename).write_text('\n'.join(s))
lookup={(r['layer'],r['config']):r for r in rows if r['split']=='validation' and r['dimension']=='total'}
panel('error-vs-bits.svg','Validation: same precision for all stages',[(labels[l]+' mean abs',colors[l],[(b,lookup[(l,f'all_{b}')]['mean_abs']) for b in levels]) for l in range(2)],'log','mean absolute probability error (log scale)')
panel('coverage-vs-bits.svg','Validation: input exact coverage and output match',[(labels[l]+' input',colors[l],[(b,lookup[(l,f'all_{b}')]['input_exact_rate']) for b in levels]) for l in range(2)]+[(labels[l]+' output match',['#7b2cbf','#40916c'][l],[(b,lookup[(l,f'all_{b}')]['output_exact_match_rate']) for b in levels]) for l in range(2)],'linear','fraction of valid values')
lo,hi=cfg['table_domain'];panel('table-cost-vs-bits.svg','Uniform Exp table: frozen domain estimate', [('8 bytes / entry','#176b87',[(b,8*((hi-lo)*(1<<b)+1)) for b in levels])],'log','estimated table bytes, log scale; 4/8/12/16 actually built')
axes=['x','c','lut_in','lut_out','out']; axis_colors=['#176b87','#db5a26','#7b2cbf','#40916c','#8d5524']
for layer in range(2):
 panel(f'axis-error-layer{layer}.svg',f'Layer {layer}: vary one stage, others fixed at 40',[(ax,col,[(b,lookup[(layer,f'{ax}_{b}')]['mean_abs']) for b in levels]) for ax,col in zip(axes,axis_colors)],'log','mean absolute probability error (log scale)')
print('generated 5 SVG plots')
