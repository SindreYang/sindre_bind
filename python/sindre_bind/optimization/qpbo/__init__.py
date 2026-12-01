"""Quadratic pseudo-Boolean optimization with partial-label semantics."""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from . import _qpbo

@dataclass(frozen=True)
class QPBOResult:
    labels: np.ndarray
    energy: float | None
    lower_bound: float
    elapsed_time: float
    method: str = 'qpbo'

    @property
    def complete(self):
        return bool(np.all(self.labels >= 0))

def _real(x,name):
    a=np.asarray(x)
    if a.dtype.kind not in 'iuf' or not np.isfinite(a).all():
        raise ValueError(f'{name} must contain finite real numbers')
    return np.ascontiguousarray(a,dtype=np.float64)

def solve(unary_cost,edges,edge_weights=None,pairwise_cost=None,*,weak=True):
    """Binary roof-duality. Unknown labels remain -1; partial energy is None.

    pairwise_cost accepts (2,2) or (M,2,2). weak=False requests strong persistency.
    """
    u=_real(unary_cost,'unary')
    if u.ndim!=2 or u.shape[0]<1 or u.shape[1]!=2:
        raise ValueError('unary must be (N,2)')
    e=np.asarray(edges)
    if e.ndim!=2 or e.shape[1]!=2 or e.dtype.kind not in 'iu':
        raise ValueError('edges must be integer (M,2)')
    if e.size and ((e<0).any() or (e>=len(u)).any() or (e[:,0]>=e[:,1]).any()):
        raise ValueError('Edges require 0 <= a < b < N')
    e=np.ascontiguousarray(e,dtype=np.int64)
    m=len(e)
    w=np.ones(m) if edge_weights is None else _real(edge_weights,'weights')
    if w.shape!=(m,):raise ValueError('weights must be (M,)')
    s=np.array([[0.,1.],[1.,0.]]) if pairwise_cost is None else _real(pairwise_cost,'pairwise')
    if s.shape not in ((2,2),(m,2,2)):raise ValueError('pairwise must be (2,2) or (M,2,2)')
    p=np.ascontiguousarray(w[:,None,None]*s,dtype=np.float64)
    start=perf_counter()
    labels,bound=_qpbo.solve(u,e,p,bool(weak))
    energy=None
    if np.all(labels>=0):
        energy=float(u[np.arange(len(u)),labels].sum()+p[np.arange(m),labels[e[:,0]],labels[e[:,1]]].sum())
    return QPBOResult(labels,energy,bound,perf_counter()-start)

__all__=['QPBOResult','solve']
