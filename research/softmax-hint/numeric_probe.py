#!/usr/bin/env python3
"""Synthetic native-f64 linear/softmax trace study; NOT a cryptographic proof.

Each native intermediate is quantized independently. Candidate arithmetic below
is solely a diagnostic, not a production rounding/lookup/overflow policy.
"""
import argparse
import json
import math
import random
import sys

GOLDILOCKS = (1 << 64) - (1 << 32) + 1


def q(x, scale):
    if not math.isfinite(x):
        raise ValueError("non-finite native value")
    return round(x * scale)  # Python nearest, ties-to-even; experiment only.


def trace(inputs, weights, biases):
    # This exact loop defines the original native computation in this probe.
    linear = [sum(x * w for x, w in zip(inputs, row)) + b
              for row, b in zip(weights, biases)]
    maximum = max(linear)
    shifted = [x - maximum for x in linear]
    exp_values = [math.exp(x) for x in shifted]
    denominator = sum(exp_values)
    outputs = [x / denominator for x in exp_values]
    return dict(inputs=inputs, weights=weights, biases=biases, linear=linear,
                maximum=maximum, shifted=shifted, exp=exp_values,
                denominator=denominator, outputs=outputs)


def summary_bytes(t):
    import hashlib
    payload = json.dumps(t, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def evaluate(t, bits, lookup_min):
    scale = 1 << bits
    qi = lambda x: q(x, scale)
    xq = list(map(qi, t['inputs']))
    wq = [list(map(qi, row)) for row in t['weights']]
    bq = list(map(qi, t['biases']))
    lq = list(map(qi, t['linear']))
    mq = qi(t['maximum'])
    sq = list(map(qi, t['shifted']))
    eq = list(map(qi, t['exp']))
    dq = qi(t['denominator'])
    oq = list(map(qi, t['outputs']))
    relations = {
        'linear': [lq[i] * scale - (sum(a*b for a, b in zip(xq, row)) + bq[i]*scale)
                   for i, row in enumerate(wq)],
        'max': [mq - max(lq)],
        'sub': [s - (l - mq) for s, l in zip(sq, lq)],
        'sum': [dq - sum(eq)],
        'division': [o * dq - e * scale for o, e in zip(oq, eq)],
    }
    minimum = -lookup_min * scale
    lookup_residual = []
    outside = []
    for i, (index, actual) in enumerate(zip(sq, eq)):
        if index < minimum or index > 0:
            outside.append(i)
        else:
            lookup_residual.append(actual - qi(math.exp(index / scale)))
    relations['exp_lookup_in_range'] = lookup_residual
    max_abs = {k: max((abs(x) for x in v), default=0) for k, v in relations.items()}
    nonzero = {k: sum(x != 0 for x in v) for k, v in relations.items()}
    # This checks only explicitly calculated integer residual terms, NOT a proof
    # of all intermediate product / accumulator bounds in a future circuit.
    integer_terms = xq + bq + lq + [mq, dq] + sq + eq + oq
    integer_terms += [v for row in wq for v in row]
    integer_terms += [v for vs in relations.values() for v in vs]
    max_integer_term = max(map(abs, integer_terms), default=0)
    if dq == 0:
        division_reason = 'quantized_denominator_zero'
    else:
        division_reason = None
    return {
        'fractional_bits': bits, 'scale': scale,
        'lookup': {'domain': [-lookup_min, 0], 'grid_entries': lookup_min*scale+1,
                   'out_of_domain_indices': outside},
        'nonzero_residual_count': nonzero, 'max_abs_integer_residual': max_abs,
        'all_candidate_equations_exact': not outside and division_reason is None and not any(nonzero.values()),
        'division_diagnostic': division_reason,
        'max_quantized_abs_error': {
            k: max((abs(qi(v)/scale-v) for v in (t[k] if isinstance(t[k], list) else [t[k]])), default=0.0)
            for k in ('linear', 'shifted', 'exp', 'denominator', 'outputs')},
        'max_logged_integer_abs': max_integer_term,
        'logged_terms_below_goldilocks_half': max_integer_term < GOLDILOCKS//2,
    }


def make_case(seed, size, kind):
    rng = random.Random(seed)
    width = min(size, 8)
    inputs = [rng.uniform(-2, 2) for _ in range(width)]
    weights = [[rng.uniform(-2, 2) for _ in range(width)] for _ in range(size)]
    biases = [rng.uniform(-0.25, 0.25) for _ in range(size)]
    if kind == 'near_tie' and size >= 2:
        weights[1] = weights[0][:]
        biases[1] = biases[0] + 2.0**-40
    if kind == 'large_gap' and size >= 2:
        biases[0] += 40.0
        biases[1] -= 40.0
    if kind == 'equal' and size >= 2:
        weights = [weights[0][:] for _ in range(size)]
        biases = [biases[0] for _ in range(size)]
    return trace(inputs, weights, biases)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3])
    p.add_argument('--sizes', type=int, nargs='+', default=[2, 8, 32])
    p.add_argument('--bits', type=int, nargs='+', default=[8, 12, 16])
    p.add_argument('--lookup-min', type=int, default=16,
                   help='candidate exp table covers [-N,0], inclusive')
    args = p.parse_args()
    if any(x < 2 or x > 1024 for x in args.sizes) or any(x < 1 or x > 24 for x in args.bits) or not 1 <= args.lookup_min <= 128:
        p.error('sizes 2..1024, bits 1..24, lookup-min 1..128 required')
    print(json.dumps({'kind':'metadata', 'source':'synthetic',
        'dtype':'Python float / binary64', 'python':sys.version.split()[0],
        'native_order':'Python builtin sum, subtract max, exp, Python builtin sum, divide',
        'quantizer':'independent nearest ties-to-even via Python round; candidate only',
        'no_proof':True, 'gpt2_claim':False, 'seeds':args.seeds, 'sizes':args.sizes,
        'bits':args.bits, 'lookup_min':args.lookup_min}, sort_keys=True))
    for seed in args.seeds:
        for size in args.sizes:
            for kind in ('random', 'near_tie', 'equal', 'large_gap'):
                t = make_case(seed, size, kind)
                for bits in args.bits:
                    result = evaluate(t, bits, args.lookup_min)
                    print(json.dumps({'kind':'sample', 'seed':seed, 'size':size,
                        'case':kind, 'trace_sha256':summary_bytes(t), 'native_trace':t,
                        'diagnostics':result}, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
