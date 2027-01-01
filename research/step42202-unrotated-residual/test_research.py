import unittest,random,math
from shared import *

class Tests(unittest.TestCase):
    def test_translation_signed_ties_boundaries(self):
        r=random.Random(42202)
        for s in [1,12,14,36,37,38,39]:
            d=1<<s;h=d//2
            aa=[j*d+h+k for j in [-3,-2,-1,0,1,2] for k in [-1,0,1]]+[-(1<<100),(1<<100)-1]
            for x in [-1<<24,-1,0,1,(1<<24)-1]+[r.randrange(-1<<24,1<<24) for _ in range(20)]:
                for a in aa:
                    self.assertEqual((d*x+a+h)//d,x+(a+h)//d)
                    self.assertEqual(int(c.rescale(c.add(c.mul(np.array([x],dtype=object),d),a),s)[0]),x+int(c.rescale(np.array([a],dtype=object),s)[0]))
    def test_signed_half_offset(self):
        for s in [14,36,39]:
            d=1<<s;self.assertEqual(c.rescale(np.array([-3*d//2,-d//2,d//2,3*d//2]),s).tolist(),[-1,0,1,2])
    def test_mean_variance_identity(self):
        r=random.Random(23)
        for bits in [16,19,25]:
            lo=-(1<<(bits-1));hi=-lo-1
            rows=[[lo]*384+[hi]*384,[hi]*768,[lo]*767+[hi]]
            rows += [[r.randrange(lo,hi+1) for _ in range(768)] for _ in range(8)]
            for row in rows:
                a=sum(row)//768;q=sum((v-a)**2 for v in row);rem=sum(row)-768*a
                self.assertEqual(768*q,768*sum(v*v for v in row)-sum(row)**2+rem**2)
                self.assertLessEqual(4*q,768*(hi-lo)**2+4*767*767//768)
                self.assertLess(q+128849,1<<(2*bits+8))
    def test_normalize_bound(self):
        r=random.Random(87)
        for row in [[0]*768,[1]*768,[-(1<<24)]*767+[(1<<24)-1]]+[[r.randrange(-1<<24,1<<24) for _ in range(768)] for _ in range(6)]:
            seen={};c.layer_norm(np.array([row]),np.ones(768,dtype=np.int64)*4096,np.zeros(768,dtype=np.int64),observe=lambda n,x,f:seen.update({n:x}))
            self.assertLess(c.bound(seen['ln.normalize_numerator']),464943848)
            self.assertLessEqual(c.bound(seen['ln.normalized']),math.ceil(464943848/4096))
    def test_softmax_instance_scales(self):
        score=np.zeros((1,4,4),dtype=np.int64)
        for f in [12,13,14,15]:
            table=np.rint(np.exp(np.arange(-196608,1)/16384)*(1<<f)).astype(np.int64)
            p=c.softmax(score,table)
            self.assertTrue(np.all(p.sum(-1)<=1<<f));self.assertEqual(p[0,0,0],1<<f)
            self.assertFalse(np.any(p[0][np.triu_indices(4,1)]))
    def test_candidate_precision_is_explicit_and_bound_to_table(self):
        z=np.zeros(768,dtype=np.int64);g=np.full(768,4096,dtype=np.int64)
        bq=np.r_[np.zeros(1536,dtype=np.int64),g]
        p=dict(g1=g,b1=z,g2=g,b2=z,wq=np.zeros((768,2304),dtype=np.int64),bq=bq,
               wo=np.eye(768,dtype=np.int64)*4096,bo=z,wf=np.zeros((768,3072),dtype=np.int64),bf=np.zeros(3072,dtype=np.int64),
               wp=np.zeros((3072,768),dtype=np.int64),bp=z)
        gt=np.zeros(20481,dtype=np.int64)
        for f in [12,13,14,15]:
            table=np.rint(np.exp(np.arange(-196608,1)/16384)*(1<<f)).astype(np.int64)
            out,st=block(np.zeros((1,768),dtype=np.int64),p,table,gt,lambda *a:None,prob_bits=f)
            self.assertTrue(np.all(st['attention_projection']==1<<(36+f)))
            self.assertTrue(np.all(out==4096))
            if f!=15:
                with self.assertRaisesRegex(AssertionError,'precision mismatch'):
                    block(np.zeros((1,768),dtype=np.int64),p,table,gt,lambda *a:None)
    def test_original_block_all_saved_intermediates(self):
        rng=np.random.default_rng(45)
        class Observer:
            def __call__(self,n,x,f):return x
            def contract(self,*a):pass
        p=dict(g1=np.full(768,4096),b1=np.zeros(768,dtype=np.int64),g2=np.full(768,4096),b2=np.zeros(768,dtype=np.int64),
               wq=rng.integers(-16,17,(768,2304)),bq=rng.integers(-8,9,2304),wo=rng.integers(-16,17,(768,768)),bo=rng.integers(-800,801,768),
               wf=rng.integers(-16,17,(768,3072)),bf=rng.integers(-8,9,3072),wp=rng.integers(-16,17,(3072,768)),bp=rng.integers(-8,9,768))
        exp=np.rint(np.exp(np.arange(-196608,1)/16384)*32768).astype(np.int64)
        gt=np.zeros(20481,dtype=np.int64);x=rng.integers(-(1<<24),1<<24,(3,768));o=Observer()
        old,st=c.block(x,p,exp,gt,o);new,nt=block(x,p,exp,gt,o)
        self.assertTrue(np.array_equal(old,new))
        for key,value in st.items():self.assertTrue(np.array_equal(value,nt['old_promoted_residual' if key=='residual' else key]),key)
    def test_ln_energy_bound_covers_exact_affine_projection(self):
        from capacity import ln_linear_energy
        rng=np.random.default_rng(42202)
        g=rng.integers(-65536,65537,768);b=rng.integers(-4096,4097,768)
        w=rng.integers(-4096,4097,(768,9));bias=rng.integers(-10000,10001,9)
        lo,hi=ln_linear_energy(g,b,w,bias)
        x=rng.integers(-(1<<24),1<<24,(8,768));x[0]=0;x[1]=-(1<<24);x[2]=np.tile([-(1<<24),(1<<24)-1],384)
        y=c.add(c.matmul(c.layer_norm(x,g,b),w),bias)
        self.assertTrue(np.all(y>=lo) and np.all(y<=hi))
    def test_static_capacity_and_conversion_guards(self):
        from capacity import ln_bounds,rescale_check
        row=ln_bounds(25)
        self.assertEqual(row['minimum_even_sqrt_bits'],58)
        self.assertFalse(row['input_guard_accepts'])
        self.assertEqual((row['z_min'],row['z_max']),(-113512,113511))
        self.assertTrue(row['mean_sum_field_safe'] and row['square_sum_field_safe'])
        for shift in [36,37,38,39]:
            r=rescale_check(((1<<24)-1)*(1<<shift),shift)
            self.assertEqual(r['quotient_bits'],25)
            self.assertEqual(r['dimension_guard'],shift==36)
    def test_wide_add_is_not_i64_wrap(self):
        a=c.add(c.mul(np.array([(1<<24)-1]),1<<39),1<<63)
        self.assertEqual(int(a[0]),((1<<24)-1)*(1<<39)+(1<<63))
if __name__=='__main__':unittest.main()
