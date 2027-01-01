"""Reusable independent integer-reference kernels, extracted from reference.py.

Research only. No production exports or proof changes. Optional observer sees
exact integer intermediates. Wide arithmetic is a numeric-reference extension,
not acceptance of values outside the production contracts.
"""
import math
import numpy as np

I64 = (1 << 63) - 1


def compact(x):
    x = np.asarray(x)
    if x.dtype == object and x.size and int(x.min()) >= -I64-1 and int(x.max()) <= I64:
        return x.astype(np.int64)
    return x


def bound(x):
    x = np.asarray(x)
    return max(abs(int(x.min())), abs(int(x.max()))) if x.size else 0


def add(x, y):
    x, y = np.asarray(x), np.asarray(y)
    if x.dtype == object or y.dtype == object or bound(x) + bound(y) > I64:
        return compact(x.astype(object) + y.astype(object))
    return x + y


def mul(x, y):
    x, y = np.asarray(x), np.asarray(y)
    if x.dtype == object or y.dtype == object or bound(x) * bound(y) > I64:
        return compact(x.astype(object) * y.astype(object))
    return x * y


def matmul(x, y):
    """Exact integer dot, using exact binary64 partials only below 2**52.

    All products/partial sums are integers representable exactly. Larger dots
    split both operands into signed base-2**15 digits and reconstruct in Python
    integers. This is offline acceleration, not a floating inference path.
    """
    x, y = np.asarray(x), np.asarray(y)
    n = x.shape[-1]
    b = n * bound(x) * bound(y)
    if b < (1 << 52):
        return np.matmul(x.astype(np.float64), y.astype(np.float64)).astype(np.int64)
    base = 1 << 15
    def digits(v):
        v = v.astype(object) if v.dtype == object else v.copy()
        result = []
        while bound(v):
            if bound(v) < base:
                result.append(v.astype(np.int64)); break
            digit = np.asarray(v % base, dtype=np.int64)
            result.append(digit)
            v = compact((v - digit) // base)
        return result or [np.zeros(v.shape, dtype=np.int64)]
    dx, dy = digits(x), digits(y)
    out = None
    for i, a in enumerate(dx):
        for j, bpart in enumerate(dy):
            assert n * bound(a) * bound(bpart) < (1 << 52)
            p = np.matmul(a.astype(np.float64), bpart.astype(np.float64)).astype(np.int64)
            term = p.astype(object) * (base ** (i+j))
            out = term if out is None else out + term
    return compact(out)


def rescale(x, shift, nearest=True):
    x = np.asarray(x)
    if shift <= 0:
        return mul(x, 1 << -shift)
    d = 1 << shift
    return compact(x // d + ((x % d >= d//2) if nearest else 0))


def layer_norm(x, gamma, beta, label='ln', observe=lambda *args: None):
    # Same Scheme A constants/rounding as the existing Block0 reference.
    n = x.shape[1]
    assert n == 768
    means, scales, squares, radicands, roots = [], [], [], [], []
    for row in x:
        vals = list(map(int, row)); mean = sum(vals) // n
        square = sum((v-mean)**2 for v in vals)
        radicand = square + 128849
        root = math.isqrt(radicand)
        scale = 464943848 // max(root+1, 64)
        means.append(mean); scales.append(scale); squares.append(square)
        radicands.append(radicand); roots.append(root)
    a = compact(np.array(means, dtype=object)[:, None])
    b = compact(np.array(scales, dtype=object)[:, None])
    centered = add(x, -a)
    numerator = mul(centered, b)
    z = rescale(numerator, 12, False)
    affine = mul(z, gamma)
    out = add(rescale(affine, 12, False), beta)
    for name, v, f in [('mean',a,12), ('centered',centered,12),
                       ('square_sum',np.array(squares,dtype=object),24),
                       ('radicand',np.array(radicands,dtype=object),24),
                       ('root',np.array(roots,dtype=object),12), ('scale',b,12),
                       ('normalize_numerator',numerator,24), ('normalized',z,12),
                       ('affine_numerator',affine,24)]:
        observe(label+'.'+name, compact(v), f)
    return compact(out)


def softmax(score, table, observe=lambda *args: None, input_fraction_bits=51):
    shift=input_fraction_bits-14
    if shift<0: raise ValueError("Softmax input grid must retain at least Q14")
    hcount, length, _ = score.shape
    clip = len(table)-1
    assert clip % (1 << 14) == 0 and int(table[0]) == 0
    # The zero-input table value defines the research instance's probability
    # scale. Q15 remains exactly the historical path; lower-precision studies
    # generate tables directly, never downscale an already rounded Q15 table.
    target = int(table[-1])
    assert target > 0 and target & (target - 1) == 0
    output_bits = target.bit_length() - 1
    p = np.zeros(score.shape, dtype=np.int64)
    cs = np.empty((hcount,length), dtype=object)
    delta_min, delta_max = None, None
    # Reuse the original deterministic smallest-grid-offset search, with the
    # approved shorter zero-tail table. Active rows only; caller handles padding.
    for h in range(hcount):
        for row in range(length):
            data = score[h,row,:row+1]
            mx = int(data.max()); lo, hi = 0, 16 << 14
            def at(offset):
                delta = add(data, -(mx + offset*(1 << shift)))
                index = rescale(delta,shift)
                assert int(index.max()) <= 0
                return table[np.asarray(np.maximum(index+clip,0),dtype=np.int64)]
            assert int(at(hi).sum()) <= target
            while lo < hi:
                mid = (lo+hi)//2
                if int(at(mid).sum()) <= target: hi = mid
                else: lo = mid+1
            cs[h,row] = mx + lo*(1 << shift)
            p[h,row,:row+1] = at(lo)
            delta = add(data,-cs[h,row])
            dmin,dmax = int(delta.min()),int(delta.max())
            delta_min = dmin if delta_min is None else min(delta_min,dmin)
            delta_max = dmax if delta_max is None else max(delta_max,dmax)
    observe('softmax.c', compact(cs), input_fraction_bits)
    observe('softmax.row_sum', p.sum(axis=-1), output_bits)
    # Full valid delta/grid/tail statistics are emitted head by head to avoid
    # keeping additional dense square tensors alive.
    for h in range(hcount):
        d = add(score[h], -cs[h,:,None])
        valid = np.tril_indices(length)
        d = compact(d[valid])
        grid = rescale(d,shift)
        observe('softmax.delta.head'+str(h),d,input_fraction_bits)
        observe('softmax.grid.head'+str(h),grid,14)
    return p
