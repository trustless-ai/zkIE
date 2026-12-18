#!/usr/bin/env python3
"""Exercise the sweep's actual quant and calc functions on auditable small cases."""
import ast
from pathlib import Path
import numpy as np
source=(Path(__file__).parent/'sweep.py').read_text();tree=ast.parse(source);env={'np':np}
for name in ['quant','calc']:
 node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name);exec(compile(ast.Module(body=[node],type_ignores=[]),'sweep.py','exec'),env)
q=env['quant'];calc=env['calc'];assert q(np.array([.5,1.5,2.5,-.5]),0).tolist()==[0.,2.,2.,-0.]
n=2; mask=np.tril(np.ones((n,n),bool)); x=np.array([[[[0.,-999.],[-70.,0.]]]],dtype=np.float32);p=np.array([[[[1.,0.],[0.,1.]]]],dtype=np.float32);V=np.ones((1,1,2,1));fb=np.zeros(3,dtype=np.int32);bits={'x':8,'c':8,'lut_in':8,'lut_out':8,'out':8};r=calc(x,p,V,mask,fb,bits,[-58,1]);assert r['valid'].sum()==3 and r['oob'].sum()==1 and r['out'].shape==x.shape;assert r['out'][0,0,0,1]==0 and np.isfinite(r['attn']).all()
n=64;mask=np.tril(np.ones((n,n),bool));x=np.zeros((1,1,n,n),np.float32);p=np.zeros_like(x)
for i in range(n):p[0,0,i,:i+1]=np.float32(1/(i+1))
fb=np.zeros(int(mask.sum()),dtype=np.int32);bits=dict.fromkeys(['x','c','lut_in','lut_out','out'],4);r=calc(x,p,np.ones((1,1,n,1)),mask,fb,bits,[-58,1]);assert not r['ok'][0,0,-1] and r['valid'].sum()==n*(n+1)//2
print('PASS RNE ties, causal mask, preserved out-of-domain value, finite V delta and zero-normalizer failure')
