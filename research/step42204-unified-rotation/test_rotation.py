import unittest,math
import numpy as np
from rotation import *
from common import numeric as c
from common.metrics import summary
from common.dataset import balanced_shards

class RotationTests(unittest.TestCase):
    def test_orthogonal_mean_axis(self):
        r=rotate(np.eye(768));np.testing.assert_allclose(r.T@r,np.eye(768),rtol=0,atol=4*768*np.finfo(float).eps)
        np.testing.assert_allclose(r[:,0],np.full(768,1/math.sqrt(768)),atol=1e-16)
        x=np.random.default_rng(7).normal(size=(4,768));u=rotate(x);u[:,0]=0
        np.testing.assert_allclose(u,rotate(x-x.mean(-1,keepdims=True)),atol=2e-15)
    def test_qk_and_vo_heads(self):
        rng=np.random.default_rng(8);q=rng.normal(size=(2,12,64));k=rng.normal(size=(3,12,64));v=rng.normal(size=(3,12,64));w=rng.normal(size=(768,9))
        for h in range(12):np.testing.assert_allclose((q[:,h]@H64)@(k[:,h]@H64).T,q[:,h]@k[:,h].T,atol=1e-13)
        p=rng.random((2,3));a=(p@v.reshape(3,768))@w
        np.testing.assert_allclose((p@heads(v.reshape(3,768)))@heads(w.T).T,a,atol=1e-12)
        impulse=np.zeros(768);impulse[64]=1;self.assertFalse(np.any(heads(impulse)[:64]))
    def test_signed_ties_and_wide(self):
        for s in [12,14,36,39]:
            d=1<<s;a=np.array([-3*d//2,-d//2,d//2,3*d//2],dtype=object)
            self.assertEqual(c.rescale(a,s).tolist(),[-1,0,1,2])
            x=np.array([-(1<<80),(1<<80)],dtype=object)
            np.testing.assert_array_equal(c.rescale(c.add(c.mul(x,d),a[:2]),s),c.add(x,c.rescale(a[:2],s)))
        x=np.array([[1<<62,-(1<<62)]]);y=np.array([[8],[8]])
        self.assertEqual(int(c.matmul(x,y)[0,0]),0)
    def test_quantization_rejects(self):
        for x in [float('inf'),float('nan'),2**70]:
            with self.assertRaises(OverflowError):quantize([x])
    def test_zero_rms_wide(self):
        x=np.zeros((1,768),dtype=object);x[0,0]=2**90
        self.assertFalse(np.any(zero_rms(x)));x[0,1]=-2**70
        self.assertFalse(np.any(zero_rms(x)))
    def test_static_energy_bound(self):
        from capacity import energy_columns,T,rescale_abs
        rng=np.random.default_rng(42)
        w=rng.integers(-200,201,size=(768,9),dtype=np.int64)
        b=rng.integers(-10000,10001,size=9,dtype=np.int64)
        bound=energy_columns(w,b)
        for scale in [0,1,1<<20,1<<30]:
            z=rng.integers(-max(scale,1),max(scale,1)+1,size=(3,768)).astype(object);z[:,0]=0
            l=zero_rms(z);actual=c.add(c.matmul(l,w),b)
            self.assertTrue(np.all(abs(actual)<=bound))
        for s in [0,12,39]:
            for a in [0,1,(1<<60)-1]:
                self.assertGreaterEqual(rescale_abs(a,s),abs(int(c.rescale(np.array([-a],dtype=object),s)[0])))
    def test_final_shared_float_identity(self):
        rng=np.random.default_rng(91);r=rotate(np.eye(768));g=rng.normal(size=768);b=rng.normal(size=768);e=rng.normal(size=(7,768));l=rng.normal(size=(2,768));l[:,0]=0
        expected=((l@r.T)*g+b)@e.T
        shared=(l@(r.T@(g[:,None]*r))+b@r)@(e@r).T
        np.testing.assert_allclose(shared,expected,rtol=1e-12,atol=1e-12)
    def test_frozen_dataset_rejects_invalid(self):
        import tempfile,json
        from common.dataset import load_cases
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'cases.json';valid=dict(tokens=[1],split='old_holdout')
            for rows in [[valid,valid],[dict(tokens=[50257],split='new_holdout')],[dict(tokens=[],split='calibration')],[dict(tokens=[2],split='unknown')]]:
                p.write_text(json.dumps(rows))
                with self.assertRaises(AssertionError):load_cases(p)
    def test_aggregate_export_roundtrip(self):
        import tempfile,subprocess,gzip,json,hashlib
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);source=root/'aggregate';source.mkdir();out=root/'public'
            raw=b'kind,value\nknown,123\n';(source/'a.csv').write_bytes(raw);(source/'private.npy').write_bytes(b'not public')
            subprocess.run([sys.executable,str(Path(__file__).with_name('export.py')),'--aggregate',str(source),'--out',str(out)],check=True)
            self.assertEqual(gzip.decompress((out/'a.csv.gz').read_bytes()),raw)
            self.assertFalse((out/'private.npy').exists())
            self.assertEqual(json.loads((out/'csv-manifest.json').read_text())['a.csv']['sha256'],hashlib.sha256(raw).hexdigest())
    def test_fixed_shards_and_metric(self):
        cs=[{'tokens':[0]*n} for n in [13,16,64,512,1024]]
        sh=balanced_shards(cs,4);self.assertEqual(sorted(sum(sh,[])),list(range(5)))
        self.assertEqual(sh,balanced_shards(cs,4));self.assertEqual(summary(np.arange(20.),np.arange(20.))['topk_overlap']['10'],1)
if __name__=='__main__':unittest.main()
