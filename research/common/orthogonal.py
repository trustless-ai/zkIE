"""Independent numeric-only native 768D orthogonal transform; no proof imports."""
import numpy as np

# Columns are the normalized constant, antisymmetric, and remaining orthogonal
# directions of R^3. This is the orthonormal DCT-II basis for three coordinates.
Q3 = np.array([[1/np.sqrt(3), 1/np.sqrt(2), 1/np.sqrt(6)],
               [1/np.sqrt(3), 0, -2/np.sqrt(6)],
               [1/np.sqrt(3), -1/np.sqrt(2), 1/np.sqrt(6)]])


def hadamard256(x):
    """Normalized Sylvester transform along the last axis; self inverse."""
    y = np.array(x, dtype=np.float64, copy=True)
    if y.shape[-1] != 256:
        raise ValueError('expected exactly256 coordinates')
    width = 1
    while width < 256:
        view = y.reshape(*y.shape[:-1], -1, 2*width)
        left = view[..., :width].copy()
        right = view[..., width:].copy()
        view[..., :width] = left + right
        view[..., width:] = left - right
        width *= 2
    return y / 16


def rotate(x, inverse=False):
    """x R or x R^T for R=Q3 tensor H256; all768 dimensions retained."""
    x = np.asarray(x, dtype=np.float64)
    if x.shape[-1] != 768:
        raise ValueError('expected native768 coordinates; padding is forbidden')
    y = hadamard256(x.reshape(*x.shape[:-1], 3, 256))
    q = Q3.T if inverse else Q3
    return np.einsum('...av,ab->...bv', y, q).reshape(x.shape)


def quantize_units(x):
    """Static/research basis encoding uses explicitly nearest-even integer units."""
    y = np.rint(np.asarray(x,dtype=np.float64))
    if not np.all(np.isfinite(y)) or y.min() < -(1<<63) or y.max() >= (1<<63):
        raise OverflowError('rotation encoding does not fit int64')
    return y.astype(np.int64)


def width(lo, hi):
    return max(1, (-int(lo)-1).bit_length()+1 if lo<0 else 1,
               int(hi).bit_length()+1 if hi>=0 else 1)


def stats(x):
    x=np.asarray(x);a=np.abs(x.astype(np.float64));lo=int(x.min());hi=int(x.max())
    p=np.unravel_index(np.argmax(a),a.shape)
    return dict(min=lo,max=hi,abs_max=float(a.max()),signed_bits=width(lo,hi),
                abs_p99=float(np.quantile(a,.99)),abs_p999=float(np.quantile(a,.999)),
                abs_p9999=float(np.quantile(a,.9999)),max_coordinate=list(map(int,p)),
                outside_signed={str(b):int(np.count_nonzero((x<-(1<<(b-1)))|(x>=(1<<(b-1)))))
                                for b in range(20,26)})


def half_offset(x, shift):
    """Python integer floor: works for signed ties and values beyond int64."""
    if shift < 0: return int(x) << -shift
    if shift == 0: return int(x)
    return (int(x)+(1<<(shift-1)))//(1<<shift)
