"""Certified sufficient precision compensation for continuous exact Exp.

Run from any directory: python3 compensation.py --output NEW_FILE.json
This is a scalar mathematical certificate, not a native kernel or proof system.
"""
import argparse
import json
from fractions import Fraction as F
from pathlib import Path

from bounds import exp_enclosure, rne, tight_interval

DOMAIN_LOW, DOMAIN_HIGH = -192, 0
BASE_B, BASE_P = 8, 8
CENTER = F(-1, 16)


def fraction(x):
    x = F(x)
    return f"{x.numerator}/{x.denominator}"


def bound(b, p):
    # An input bucket has diameter <= 2^-b; exp is 1-Lipschitz on [-192,0].
    # The output integer adds at most half an output step of rounding error.
    return F(1, 2**b) + F(1, 2**(p + 1))


def candidates(max_bits):
    lower = F(1, 512)
    records = []
    for b in range(BASE_B, max_bits + 1):
        for p in range(BASE_P, max_bits + 1):
            if b == BASE_B and p == BASE_P:
                category = 'same_precision'
            elif b > BASE_B and p == BASE_P:
                category = 'input_only'
            elif b == BASE_B and p > BASE_P:
                category = 'output_only'
            else:
                category = 'mixed'
            value = bound(b, p)
            records.append({'b': b, 'p': p, 'input_added_bits': b - BASE_B,
                            'output_added_bits': p - BASE_P, 'category': category,
                            'hint_upper': fraction(value),
                            'upper_le_quantized_lower': value <= lower})
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path,
                        help='new JSON output path; existing files are never overwritten')
    parser.add_argument('--max-bits', type=int, default=20,
                        help='inclusive search bound for both bit counts (default: 20)')
    args = parser.parse_args()
    if args.max_bits < BASE_B:
        parser.error('--max-bits must be at least 8')

    # exp(-8) < 1/512 < 1 by this rational enclosure; continuity gives
    # a witness x in (-8,0) where exp(x)=1/512. Every Qbase output is an
    # integer multiple of 1/256, hence its error there is >= 1/512.
    low8, high8 = exp_enclosure(F(-8))
    assert high8 < F(1, 512)
    center_lo, center_hi = exp_enclosure(CENTER)
    center_min, center_max = rne(center_lo * 256), rne(center_hi * 256)
    if center_min != center_max:
        raise ArithmeticError('center rounding not certified; refine enclosure')
    center_grid = center_min
    center_rows = []
    for b in (8, 9, 10, 13, 14):
        scale = 2**b
        q = int(CENTER * scale)
        lo, hi, bucket = tight_interval(q, scale, 256, DOMAIN_LOW, DOMAIN_HIGH)
        # Explicit rational enclosures make the rounded endpoint decisions
        # independently auditable; exact endpoint inclusion is retained.
        left_lo, left_hi = exp_enclosure(bucket.low)
        right_lo, right_hi = exp_enclosure(bucket.high)
        center_rows.append({'b': b, 'p': 8, 'q': q, 'lo': lo, 'hi': hi,
                            'bucket': {'low': fraction(bucket.low), 'high': fraction(bucket.high),
                                       'low_closed': bucket.low_closed, 'high_closed': bucket.high_closed},
                            'scaled_left_exp_enclosure': [fraction(left_lo * 256), fraction(left_hi * 256)],
                            'scaled_right_exp_enclosure': [fraction(right_lo * 256), fraction(right_hi * 256)]})
    rows = candidates(args.max_bits)
    passing = [r for r in rows if r['upper_le_quantized_lower']]
    smallest_total = min((r['input_added_bits'] + r['output_added_bits'] for r in passing), default=None)
    minima = [r for r in passing if r['input_added_bits'] + r['output_added_bits'] == smallest_total]
    result = {
        'scope': 'exact real exp, continuous x in [-192,0]; no native floating-point kernel claim',
        'baseline': {'b': BASE_B, 'p': BASE_P,
                     'definition': 'RNE(256*exp(RNE(256*x)/256))/256',
                     'reference': 'exp(x)', 'error_unit': 'absolute real output'},
        'quantized_lower_certificate': {
            'lower': fraction(F(1, 512)), 'exp_minus_8_enclosure': [fraction(low8), fraction(high8)],
            'argument': 'exp(-8)<1/512<exp(0); continuity supplies x in (-8,0) with exp(x)=1/512. Every baseline output belongs to (1/256)Z.',
            'qualification': 'A proved lower bound, not a claimed exact worst-case error.'},
        'hint_upper_certificate': {
            'formula': '2^-b + 2^-(p+1)',
            'argument': 'Both the actual x and any admitted witness x lie in the same RNE input bucket, whose diameter is at most 2^-b; exp has derivative at most 1 on the domain. RNE adds at most 2^-(p+1).',
            'qualification': 'For every allowed output including interval endpoints; sufficient upper bound, not a claimed exact worst-case error.'},
        'search': {'max_bits_inclusive': args.max_bits, 'records': rows,
                   'minimum_total_added_bits_among_certified_candidates': smallest_total,
                   'minimum_total_candidates': minima,
                   'interpretation': 'Minimum only for this sufficient certificate within the stated search. Failure of the certificate is not proof that the real inequality fails.'},
        'center_regression': {'x': fraction(CENTER), 'reference_scaled_enclosure': [fraction(center_lo * 256), fraction(center_hi * 256)],
                              'center_grid_integer': center_grid, 'buckets': center_rows,
                              'qualification': 'A pointwise distinction only; not a global error, kernel, Softmax, or external implementation result.'}
    }
    with args.output.open('x', encoding='utf-8') as out:
        json.dump(result, out, indent=2, sort_keys=True)
        out.write('\n')


if __name__ == '__main__':
    main()
