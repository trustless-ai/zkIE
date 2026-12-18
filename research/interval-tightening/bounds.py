"""Certified continuous-bucket bounds for exp followed by round-to-nearest-even.

All inputs are exact integers/Fractions; no floating-point arithmetic is used.
The kernel hypothesis is |kernel(x)-exp(x)| <= epsilon in *real output*
units for every x in the domain. epsilon=0 is exact exp. The returned set
is exact for the continuous bucket and an independently selectable error in
[-epsilon, epsilon], not necessarily the set attained by a discrete float
kernel. No sampled error is promoted to a kernel guarantee.
"""
from dataclasses import dataclass
from fractions import Fraction as F


@dataclass(frozen=True)
class Interval:
    low: F
    high: F
    low_closed: bool = True
    high_closed: bool = True

    def __post_init__(self):
        object.__setattr__(self, 'low', F(self.low))
        object.__setattr__(self, 'high', F(self.high))
        if self.low > self.high or (self.low == self.high and not (self.low_closed and self.high_closed)):
            raise ValueError('empty interval')


def intersection(a, b):
    low, high = max(a.low, b.low), min(a.high, b.high)
    lc = (a.low_closed if low == a.low else True) and (b.low_closed if low == b.low else True)
    hc = (a.high_closed if high == a.high else True) and (b.high_closed if high == b.high else True)
    return Interval(low, high, lc, hc)


def input_bucket(q, scale, domain):
    """RNE(x * scale) == q, intersected with the supplied real domain."""
    if not isinstance(q, int) or not isinstance(scale, int) or scale <= 0:
        raise ValueError('q and positive scale must be integers')
    closed = q % 2 == 0
    return intersection(Interval(F(2*q-1, 2*scale), F(2*q+1, 2*scale), closed, closed), domain)


def exp_enclosure(x, terms=24):
    """Return rigorous rational lower and upper bounds for exp(x).

    Scale x by 2**k until |x| <= 1/2. Bound the Taylor tail by a
    geometric series using the ratio bound |x|/(terms+2); then square k
    times using positivity. Bounds converge to the true value.
    """
    x = F(x)
    if terms < 1:
        raise ValueError('terms must be positive')
    if not x:
        return F(1), F(1)
    k = 0
    while abs(x) > F(1, 2):
        x /= 2
        k += 1
    total, term = F(1), F(1)
    for i in range(1, terms + 1):
        term *= x / i
        total += term
    first = abs(term * x / (terms + 1))
    remainder = first / (1 - abs(x) / (terms + 2))
    lo, hi = total - remainder, total + remainder
    if lo <= 0:
        raise ArithmeticError('increase Taylor terms')
    for _ in range(k):
        lo, hi = lo * lo, hi * hi
    return lo, hi


def rne(value):
    """Round an exact rational to nearest integer, ties to even."""
    x = F(value)
    n = x.numerator // x.denominator
    rem = x - n
    if rem < F(1, 2):
        return n
    if rem > F(1, 2):
        return n + 1
    return n if n % 2 == 0 else n + 1


def _endpoint_round(x, lower, closed):
    """Least/greatest RNE integer at a real interval endpoint or its limit."""
    x = F(x)
    n = x.numerator // x.denominator
    if x - n != F(1, 2) or closed:
        return rne(x)
    return n + 1 if lower else n


def _certify_endpoint(x, offset, scale, lower, closed, max_terms):
    # The transformed endpoint is scale*(exp(x)+offset). For nonzero
    # rational x it cannot equal a rational half-integer (Lindemann's
    # theorem); x=0 is evaluated exactly. Thus refinement decides ties.
    terms = 8
    while terms <= max_terms:
        lo, hi = exp_enclosure(x, terms)
        lo, hi = scale * (lo + offset), scale * (hi + offset)
        a = _endpoint_round(lo, lower, closed)
        b = _endpoint_round(hi, lower, closed)
        if a == b:
            return a
        terms *= 2
    raise ArithmeticError('endpoint not certified within max_terms')


def tight_interval(q, input_scale, output_scale, domain_low, domain_high,
                   epsilon=F(0), domain_low_closed=True, domain_high_closed=True,
                   max_terms=512):
    """Return (minimum integer, maximum integer, clipped input Interval).

    output integer = RNE(output_scale * (exp(x) + error)), where x is in
    the RNE input bucket intersected with the domain and |error|<=epsilon.
    epsilon, domain endpoints must be rational (prefer Fraction, not float).
    This is the tight integer hull of the stated continuous relaxation.
    The hypothesis does not prove a particular kernel obeys epsilon.
    """
    if not isinstance(output_scale, int) or output_scale <= 0:
        raise ValueError('output_scale must be a positive integer')
    epsilon = F(epsilon)
    if epsilon < 0:
        raise ValueError('epsilon must be nonnegative')
    domain = Interval(F(domain_low), F(domain_high), domain_low_closed, domain_high_closed)
    bucket = input_bucket(q, input_scale, domain)
    low = _certify_endpoint(bucket.low, -epsilon, output_scale, True, bucket.low_closed, max_terms)
    high = _certify_endpoint(bucket.high, epsilon, output_scale, False, bucket.high_closed, max_terms)
    return low, high, bucket
