"""Local submodular approximation with a Hamming trust region."""
from time import perf_counter
import numpy as np
from .._binary import prepare_binary
from ..pairwise import OptimizationResult
from . import _lsa_tr

def solve(unary_cost,edges,edge_weights=None,pairwise_cost=None,*,
          init_labels=None,max_iterations=100,tolerance=1e-8,initial_penalty=None):
    u,e,p=prepare_binary(unary_cost,edges,edge_weights,pairwise_cost)
    if init_labels is None:
        init=np.argmin(u,axis=1)
    else:
        init=np.asarray(init_labels)
        if init.shape!=(len(u),) or init.dtype.kind not in 'iub' or not np.all((init==0)|(init==1)):
            raise ValueError('Initial labels must be binary with shape (N,)')
    if not isinstance(max_iterations,(int,np.integer)) or isinstance(max_iterations,(bool,np.bool_)) or not 1<=max_iterations<=2**31-2:
        raise ValueError('max_iterations must be positive int32')
    if initial_penalty is None:
        initial_penalty=0.1*max(float(np.max(np.abs(u))),float(np.max(np.abs(p),initial=0)))
    start=perf_counter()
    labels,energy,iterations=_lsa_tr.solve(u,e,p,np.ascontiguousarray(init,dtype=np.int32),
        int(max_iterations),float(tolerance),float(initial_penalty))
    return OptimizationResult(labels=labels,energy=energy,method='lsa_tr',
                              elapsed_time=perf_counter()-start,iterations=iterations)

__all__=['solve']
