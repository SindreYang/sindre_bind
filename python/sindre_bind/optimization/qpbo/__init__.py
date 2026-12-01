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

from .._binary import prepare_binary

def solve(unary_cost,edges,edge_weights=None,pairwise_cost=None,*,weak=True):
    """Binary roof-duality; unknown labels remain -1."""
    u,e,p=prepare_binary(unary_cost,edges,edge_weights,pairwise_cost)
    m=len(e)
    start=perf_counter()
    labels,bound=_qpbo.solve(u,e,p,bool(weak))
    energy=None
    if np.all(labels>=0):
        energy=float(u[np.arange(len(u)),labels].sum()+p[np.arange(m),labels[e[:,0]],labels[e[:,1]]].sum())
    return QPBOResult(labels,energy,bound,perf_counter()-start)

__all__=['QPBOResult','solve']
