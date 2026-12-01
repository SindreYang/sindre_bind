"""TRW-S pairwise optimization (research use only)."""
from time import perf_counter
import numpy as np

from . import _trws


def _real(value, name):
    a = np.asarray(value)
    if a.dtype.kind not in 'iuf' or not np.isfinite(a).all():
        raise ValueError(f'{name} must contain finite real numbers')
    return np.ascontiguousarray(a, dtype=np.float64)


def solve(unary_cost, edges, edge_weights, pairwise_cost=None, *,
          max_iterations=100, tolerance=1e-8):
    """Minimize a pairwise energy using sequential tree-reweighted messages.

    Pairwise costs may be asymmetric, signed and nonmetric. Edges must be
    oriented from smaller to larger site indices. The returned energy and
    lower bound are in original cost units. The algorithm is approximate.
    """
    from ..pairwise import OptimizationResult
    unary = _real(unary_cost, 'unary')
    if unary.ndim != 2 or not 1 <= unary.shape[0] or not 2 <= unary.shape[1] <= 4096:
        raise ValueError('unary must have shape (N, K), N>=1, 2<=K<=4096')
    e = np.asarray(edges)
    if e.ndim != 2 or e.shape[1] != 2 or e.dtype.kind not in 'iu':
        raise ValueError('edges must be integer (M, 2)')
    if e.size and ((e < 0).any() or (e >= len(unary)).any() or (e[:,0] >= e[:,1]).any()):
        raise ValueError('Edges require 0 <= first < second < number of sites')
    e = np.ascontiguousarray(e, dtype=np.int64)
    weights = _real(edge_weights, 'weights')
    if weights.shape != (len(e),):
        raise ValueError('weights must have shape (M,)')
    k = unary.shape[1]
    smooth = np.ones((k,k), dtype=np.float64)-np.eye(k) if pairwise_cost is None else _real(pairwise_cost, 'pairwise')
    if smooth.shape != (k,k):
        raise ValueError('pairwise must have shape (K,K)')
    if not isinstance(max_iterations, (int,np.integer)) or isinstance(max_iterations,(bool,np.bool_)) or not 1 <= max_iterations <= 2**31-2:
        raise ValueError('max_iterations must be a positive int32')
    tolerance = float(tolerance)
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError('tolerance must be finite and nonnegative')
    start = perf_counter()
    labels, energy, lower, iterations = _trws.solve(unary,e,weights,smooth,int(max_iterations),tolerance)
    return OptimizationResult(labels=labels, energy=energy, method='trws',
                              elapsed_time=perf_counter()-start,
                              lower_bound=lower, iterations=iterations)


__all__ = ['solve']
