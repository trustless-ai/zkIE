"""Research-only numeric comparisons; no inference or proof implementation."""
import numpy as np


def errors(delta):
    """Signed difference is candidate minus reference; quantiles use absolute error."""
    d = np.asarray(delta, dtype=np.float64)
    if not d.size or not np.isfinite(d).all():
        raise ValueError('error array must be nonempty and finite')
    d = d.ravel()
    absolute = np.abs(d)
    mean = float(d.mean())
    # Direct centering avoids cancellation in RMSE**2 - mean**2.
    return dict(mae=float(absolute.mean()), rmse=float(np.sqrt(np.mean(d*d))),
                signed_mean=mean, centered_rmse=float(np.sqrt(np.mean((d-mean)**2))),
                max=float(absolute.max()), p99=float(np.quantile(absolute, .99)),
                p999=float(np.quantile(absolute, .999)))


def _log_softmax(logits):
    shifted = logits - np.max(logits)
    if not np.isfinite(shifted).all():
        raise ValueError('logit range exceeds float64 subtraction capacity')
    return shifted - np.log(np.exp(shifted).sum())


def summary(candidate, reference, topk=(5, 10, 50)):
    """Compare one final effective token's full-vocabulary logits in real units.

    Inputs must be same-shaped finite 1D arrays, already dequantized. Probability
    KL is reference || candidate, in nats, computed using log-softmax even where
    exp underflows. Stable ranking uses ascending vocabulary ID to break ties.
    """
    c, r = (np.asarray(x, dtype=np.float64) for x in (candidate, reference))
    if c.ndim != 1 or c.shape != r.shape or not c.size:
        raise ValueError('logits must be matching nonempty 1D vocabulary arrays')
    if not np.isfinite(c).all() or not np.isfinite(r).all():
        raise ValueError('logits must be finite')
    result = errors(c-r)
    cl, rl = _log_softmax(c), _log_softmax(r)
    cp, rp = np.exp(cl), np.exp(rl)
    pd = cp-rp
    result.update(probability_mae=float(np.abs(pd).mean()),
                  probability_max=float(np.abs(pd).max()),
                  probability_l1=float(np.abs(pd).sum()),
                  probability_tv=float(.5*np.abs(pd).sum()),
                  probability_kl_reference_candidate_nats=float(np.sum(rp*(rl-cl))))
    ci, ri = np.argsort(-c, kind='stable'), np.argsort(-r, kind='stable')
    result.update(top1_candidate=int(ci[0]), top1_reference=int(ri[0]),
                  top1_agrees=bool(ci[0] == ri[0]))
    result['topk_overlap'] = {}
    for k in topk:
        if not isinstance(k, int) or k <= 0:
            raise ValueError('top-k must be positive integers')
        n = min(k, c.size)
        result['topk_overlap'][str(k)] = len(set(ci[:n]) & set(ri[:n]))/n
    result['vocabulary_size'] = int(c.size)
    return result
