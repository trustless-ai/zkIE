"""Shared wide-integer research Block composition; no production API."""
import numpy as np
from common import numeric as c

def block(x,p,exp,gt,obs,prob_bits=15, normalize=c.layer_norm):
    """Research composition with instance-derived Q/K/V and attention precision.

    Both residual orders are evaluated in wide integers and checked at every
    layer. Lower probability precision is restricted by the runner to block11.
    """
    assert int(exp[-1]) == 1 << prob_bits, "probability table/instance precision mismatch"
    length=len(x);saved={}
    def stage(name,v,f):
        v=c.compact(v);obs(name,v,f);saved[name]=v;return v
    stage('input',x,12)
    l1=stage('ln1',normalize(x,p['g1'],p['b1'],'ln1',obs),12)
    fq,fk,fv=map(int,p.get('qkv_fraction_bits',(24,24,24)))
    split='wq0' in p
    qs=[]
    for j,f in enumerate((fq,fk,fv)):
        if split:
            t=c.add(c.matmul(l1,p['wq'+str(j)]),p['bq'+str(j)])
        else:
            t=c.add(c.matmul(l1,p['wq'][:,j*768:(j+1)*768]),c.mul(p['bq'][j*768:(j+1)*768],4096))
        qs.append(t.reshape(length,12,64).transpose(1,0,2))
    q,k,v=qs
    if fq==fk==fv:
        stage('qkv',np.concatenate([t.transpose(1,0,2).reshape(length,768) for t in qs],axis=1),fq)
    for n,t,f in zip(('q','k','v'),qs,(fq,fk,fv)):stage(n,t,f)
    sf=fq+fk+3
    score=stage('score',c.matmul(q,k.transpose(0,2,1)),sf)
    prob=stage('probability',c.softmax(score,exp,obs,input_fraction_bits=sf),prob_bits)
    assert not np.any(prob[:,np.triu_indices(length,1)[0],np.triu_indices(length,1)[1]])
    context=stage('context',c.matmul(prob,v),fv+prob_bits)
    concat=context.transpose(1,0,2).reshape(length,768)
    pf=fv+prob_bits+int(p.get('wo_fraction_bits',12));shift=pf-12
    bias_shift=int(p.get('bo_fraction_bits',51))-pf
    if shift<0 or bias_shift<0:raise ValueError('unsupported residual/bias precision alignment')
    bd=1<<bias_shift;assert not np.any(p['bo']%bd)
    op=stage('attention_projection',c.add(c.matmul(concat,p['wo']),p['bo']//bd),pf)
    old=stage('old_promoted_residual',c.add(c.mul(x,1<<shift),op),pf)
    rounded=stage('attention_q12',c.rescale(op,shift),12)
    shared=stage('shared',c.add(x,rounded),12)
    assert np.array_equal(shared,c.rescale(old,shift)), 'residual1 translation'
    l2=stage('ln2',normalize(shared,p['g2'],p['b2'],'ln2',obs),12)
    fc=stage('fc',c.add(c.matmul(l2,p['wf']),c.mul(p['bf'],4096)),24)
    grid=stage('gelu.grid',c.rescale(fc,12),12)
    gelu=stage('gelu',c.add(c.mul(np.maximum(grid,0),4),gt[np.asarray(np.minimum(np.abs(grid),5*4096),dtype=np.int64)]),14)
    projection=stage('projection',c.add(c.matmul(gelu,p['wp']),c.mul(p['bp'],16384)),26)
    m=stage('mlp',c.rescale(projection,14),12)
    out=stage('output',c.add(shared,m),12)
    assert np.array_equal(out,c.rescale(c.add(c.mul(shared,1<<14),projection),14)), 'residual2 translation'
    return out,saved
