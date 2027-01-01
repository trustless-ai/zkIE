import sys,unittest,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from common.precision import *
from common.rotated import zero_rms
from common import numeric as c

class PrecisionTests(unittest.TestCase):
    def test_initial_zero_and_boundary(self):
        self.assertEqual(initial_fraction(0,29),24)
        self.assertEqual(initial_fraction(np.nextafter(0.,1.),29),24)
        self.assertLess(initial_fraction(1e308,29),0)
        m=(1<<28)-1
        self.assertEqual(initial_fraction(m/2**24,29),24)
        self.assertEqual(initial_fraction(np.nextafter(m/2**24,math.inf),29),23)
        for a in [-1,float('nan'),float('inf')]:
            with self.assertRaises(ValueError):initial_fraction(a,29)
    def test_signed_asymmetry(self):
        self.assertTrue(signed_fits(-128,127,8));self.assertFalse(signed_fits(-128,128,8));self.assertFalse(signed_fits(-129,0,8))
    def test_calibration_highest_and_once_quantized(self):
        xs=[np.array([[4096,-4096],[8192,0]])];w=np.array([[10.1],[.3]]);b=np.array([.17])
        qw,qb,info=select_port(xs,w,b,29)
        f=info['fraction_bits'];np.testing.assert_array_equal(qw,quantize(w,f-12));np.testing.assert_array_equal(qb,quantize(b,f))
        self.assertTrue(info['attempts'][-1]['accepted']);self.assertTrue(all(not r['accepted'] for r in info['attempts'][:-1]))
    def test_no_unsafe_fallback(self):
        with self.assertRaises(ValueError):select_port([np.array([[4096]])],np.array([[1e12]]),np.array([0.]),29)
    def test_derived(self):
        d=derived((23,22,21),15)
        self.assertEqual((d['score'],d['softmax_shift'],d['context'],d['projection'],d['residual_shift']),(48,34,36,48,36))
        with self.assertRaises(ValueError):derived((11,24,24),15)
    def test_floor_half_signed_ties(self):
        for s in [14,31,34,37,39]:
            a=1<<s;x=np.array([-3*a//2,-a//2,a//2,3*a//2],dtype=object)
            np.testing.assert_array_equal(c.rescale(x,s),[-1,0,1,2])
            for d in [-1,1]:np.testing.assert_array_equal(c.rescale(x+d,s),np.array([int(v+d+a//2)//a for v in x]))
    def test_softmax_precision_scale_invariance(self):
        table=np.rint(np.exp(np.arange(-12*16384,1)/16384)*32768).astype(np.int64)
        x=np.array([[[0,0],[-(1<<30),0]]],dtype=np.int64)
        a=c.softmax(x,table,input_fraction_bits=40)
        b=c.softmax(x*1024,table,input_fraction_bits=50)
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(c.softmax(x,table),c.softmax(x,table,input_fraction_bits=51))
        with self.assertRaises(ValueError):c.softmax(x,table,input_fraction_bits=13)
    def test_block_precision_identity_and_bias_alignment(self):
        from common.block import block
        p={k:None for k in ('g1','b1','g2','b2')}
        p.update(qkv_fraction_bits=np.array([23,22,21]),wo_fraction_bits=12,bo_fraction_bits=48)
        for j in range(3):p['wq'+str(j)]=np.zeros((768,768),dtype=np.int64);p['bq'+str(j)]=np.zeros(768,dtype=np.int64)
        p.update(wo=np.zeros((768,768),dtype=np.int64),bo=np.zeros(768,dtype=np.int64),wf=np.zeros((768,3072),dtype=np.int64),bf=np.zeros(3072,dtype=np.int64),wp=np.zeros((3072,768),dtype=np.int64),bp=np.zeros(768,dtype=np.int64))
        p['bq0'][:]=1<<23;p['bq1'][:]=-(1<<22)
        table=np.rint(np.exp(np.arange(-12*16384,1)/16384)*32768).astype(np.int64)
        x=np.arange(768,dtype=np.int64)[None,:]-384;seen={}
        out,st=block(x,p,table,np.zeros(20481,dtype=np.int64),lambda n,v,f:seen.update({n:f}),normalize=zero_rms)
        np.testing.assert_array_equal(out,x)
        self.assertTrue(np.all(st['q']==1<<23));self.assertTrue(np.all(st['k']==-(1<<22)))
        self.assertEqual([seen[n] for n in ('q','k','v','score','context','attention_projection')],[23,22,21,48,36,48])
        p['bo_fraction_bits']=47
        with self.assertRaises(ValueError):block(x,p,table,np.zeros(20481,dtype=np.int64),lambda *args:None,normalize=zero_rms)
    def test_static_bound(self):
        rng=np.random.default_rng(5);w=rng.integers(-30,31,(768,3));b=rng.integers(-99,100,3)
        bound=normalization_energy_columns(w,b)
        for scale in [1,1024,1<<20]:
            x=rng.integers(-scale,scale+1,(4,768));z=zero_rms(x)
            self.assertTrue(np.all(abs(c.add(c.matmul(z,w),b))<=bound))
if __name__=='__main__':unittest.main()
