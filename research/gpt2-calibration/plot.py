#!/usr/bin/env python3
"""Dependency-free SVG plots from published node statistics."""
import argparse, html, json, math
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('analysis',type=Path); a=p.parse_args().analysis
stats=json.loads((a/'statistics.json').read_text()); candidates=json.loads((a/'candidates.json').read_text())
common=sorted(n for n in candidates if n.startswith('layer0.') and n.replace('layer0.','layer1.',1) in candidates)
height=90+len(common)*25
parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{height}">','<rect width="100%" height="100%" fill="white"/>','<text x="20" y="25" font-family="sans-serif" font-size="18">Calibration: maximum lossless fractional bits by layer</text>']
for i,n in enumerate(common):
    y=55+i*25; a0=candidates[n]['fractional_bits']; a1=candidates[n.replace('layer0.','layer1.',1)]['fractional_bits']; parts += [f'<text x="4" y="{y+9}" font-family="monospace" font-size="10">{html.escape(n[7:])}</text>',f'<rect x="370" y="{y-2}" width="{a0*3}" height="8" fill="#277da1"/><text x="{375+a0*3}" y="{y+5}" font-size="9">{a0}</text>',f'<rect x="370" y="{y+9}" width="{a1*3}" height="8" fill="#f8961e"/><text x="{375+a1*3}" y="{y+16}" font-size="9">{a1}</text>']
parts.append('<text x="740" y="25" font-size="12" fill="#277da1">blue Layer 0</text><text x="840" y="25" font-size="12" fill="#f8961e">orange Layer 1</text></svg>'); (a/'layer-comparison.svg').write_text('\n'.join(parts))
nodes=['layer0.ln1.output','layer0.softmax.output','layer1.mlp.act.output']; colors=['#277da1','#f8961e','#43aa8b']; hs=[stats['calibration'][n]['frac_hist'] for n in nodes]; maxlog=max(math.log10(v+1) for h in hs for v in h)
parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="500">','<rect width="100%" height="100%" fill="white"/>','<text x="20" y="25" font-family="sans-serif" font-size="18">Calibration lossless fractional-bit histograms (log count)</text>','<path d="M70 50 V420 H950" stroke="black" fill="none"/>']
for n,c,h in zip(nodes,colors,hs):
    pts=' '.join(f'{70+i*880/149:.1f},{420-math.log10(v+1)*360/maxlog:.1f}' for i,v in enumerate(h)); parts.append(f'<polyline fill="none" stroke="{c}" stroke-width="2" points="{pts}"/>'); parts.append(f'<text x="{100+nodes.index(n)*270}" y="470" fill="{c}" font-size="12">{html.escape(n)}</text>')
parts += ['<text x="70" y="440" font-size="12">0 fractional bits</text>','<text x="850" y="440" font-size="12">149 fractional bits</text>',f'<text x="5" y="55" font-size="11">10^{maxlog:.1f}</text>','<text x="45" y="420" font-size="11">0</text></svg>']; (a/'fraction-distributions.svg').write_text('\n'.join(parts))
