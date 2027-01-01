from shared import *
import unittest
class Tests(unittest.TestCase):
    def test_center_lattice(self):
        lo=np.zeros((3,768),dtype=np.int64);hi=lo.copy();lo[1,0]=-M-4097;hi[1,0]=-M+4096
        cfg=choose(lo,hi,'center');self.assertEqual(cfg['center_q24'][0]%4096,0)
        self.assertEqual(cfg['center_q24'][1:], [0]*767)
    def test_signed_boundary(self):
        lo=np.full((3,768),-100);hi=np.full((3,768),100);lo[1,0]=-M;hi[1,0]=M-1
        self.assertEqual(choose(lo,hi,'center')['center_q24'][0],0)
        hi[0,1]=M;cfg=choose(lo,hi,'qk_pow2');self.assertNotEqual(cfg['d'][1],1)
    def test_softmax_integer_translation_and_mask(self):
        table=np.rint(np.exp(np.arange(-12*16384,1)/16384)*32768).astype(np.int64)
        score=np.array([[[1<<62,0,0],[0,-(1<<62),0],[-123456789,1<<40,17]]],dtype=object)
        shifts=np.array([[(1<<61)+1,-(1<<60)+13,1<<37]],dtype=object)
        ac=[];bc=[];p=c.softmax(score,table,lambda n,x,f:ac.append(x) if n=='softmax.c' else None)
        q=c.softmax(c.add(score,-shifts[:,:,None]),table,lambda n,x,f:bc.append(x) if n=='softmax.c' else None)
        self.assertTrue(np.array_equal(p,q));self.assertTrue(np.array_equal(ac[0],c.add(bc[0],shifts)))
        self.assertTrue(np.all(p[:,np.triu_indices(3,1)[0],np.triu_indices(3,1)[1]]==0))
    def test_half_ties_translation(self):
        for s in [14,36,39]:
            d=1<<s
            for x in [-2**24,-1,0,2**24-1]:
                for n in [-3,-1,1,3]:
                    for near in [-1,0,1]:
                        a=n*(d//2)+near;self.assertEqual(int(c.rescale(np.array([x*d+a],dtype=object),s)[0]),x+int(c.rescale(np.array([a],dtype=object),s)[0]))
    def test_power_scaling_is_not_integer_identity(self):
        self.assertFalse(np.array_equal(c.quantize(np.array([1/4096])/2),np.array([.5])))
        self.assertEqual(int(c.quantize(np.array([1/4096])/2)[0]),0)
    def test_vo_only_necessary_channels(self):
        lo=np.full((3,768),-100);hi=-lo;hi[2,7]=VM
        cfg=choose(lo,hi,'qk_vo');self.assertEqual(cfg['e'][7],.5);self.assertEqual(sum(v!=1 for v in cfg['e']),1)
    def test_bias_rne_ties_are_not_arbitrary_integer_translation(self):
        # Exact K-only encoding must check the post-quantization bias lattice.
        self.assertEqual(int(c.quantize(np.array([.5/4096]))[0]),0)
        self.assertEqual(int(c.quantize(np.array([-.5/4096]))[0]),0)
        self.assertNotEqual(int(c.quantize(np.array([.5/4096-1/4096]))[0]),-1)
    def test_real_inverse_algebra(self):
        rng=np.random.default_rng(42203);q=rng.normal(size=(3,64));k=rng.normal(size=(5,64));v=rng.normal(size=(5,64));w=rng.normal(size=(64,7));center=rng.normal(size=64)
        d=2.**rng.integers(-2,3,size=64);e=2.**rng.integers(-2,3,size=64)
        np.testing.assert_allclose((q*d)@((k-center)/d).T,q@k.T-(q@center)[:,None],rtol=1e-13,atol=1e-13)
        p=rng.random(size=(3,5));p/=p.sum(1)[:,None]
        np.testing.assert_allclose((p@(v*e))@(w/e[:,None]),(p@v)@w,rtol=1e-13,atol=1e-13)
    def test_shared_metric_schema_adapter(self):
        from analyze import metric_row
        raw=metrics.summary(np.arange(100,dtype=float),np.arange(100,dtype=float))
        row=metric_row(raw)
        self.assertEqual([row[k] for k in ['top5','top10','top50']], [1.,1.,1.])
        self.assertEqual(row['mae'],0.)
        self.assertNotIn('topk_overlap',row)
if __name__=='__main__':unittest.main()
