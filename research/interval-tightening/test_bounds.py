from fractions import Fraction as F
from bounds import Interval, input_bucket, tight_interval, exp_enclosure, rne, _endpoint_round

assert [rne(F(n,2)) for n in (-5,-3,-1,1,3,5)] == [-2,-2,0,0,2,2]
assert _endpoint_round(F(1,2),True,False)==1
assert _endpoint_round(F(1,2),False,False)==0
assert _endpoint_round(F(1,2),True,True)==0
assert _endpoint_round(F(3,2),False,True)==2
D=Interval(-192,0)
assert input_bucket(0,16,D)==Interval(F(-1,32),F(0),True,True)
assert input_bucket(-1,16,D)==Interval(F(-3,32),F(-1,32),False,False)
for b in (8,9,10,13,14):
 lo,hi,_=tight_interval(-(1<<b)//16,1<<b,256,-192,0)
 assert (lo,hi)==((240,240) if b==14 else (240,241)), (b,lo,hi)
 print('scalar',b,lo,hi,flush=True)
a,b=exp_enclosure(F(-1,16)); assert 240 < 256*a < 256*b < F(481,2)
assert tight_interval(0,256,256,-192,0)[1]==256
print('bounds regression PASS',flush=True)
# Exact output tie at exp(0)+3/512: 257.5, rounded to even 258 only
# when the domain includes zero; open right endpoint yields the left limit 257.
assert tight_interval(0,256,256,-192,0,F(3,512))[1] == 258
assert tight_interval(0,256,256,-192,0,F(3,512),domain_high_closed=False)[1] == 257
print('open/closed exact output tie PASS', flush=True)
