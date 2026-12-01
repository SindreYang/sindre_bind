"""Optional regular-grid maximum flow, source=0 and sink=1."""
from time import perf_counter
import numpy as np
from importlib import import_module
_region_push_relabel = import_module('._region_push_relabel', __name__)
from ..pairwise import OptimizationResult

def _capacity(value):
    a=np.asarray(value)
    if a.dtype.kind not in 'iub' or (a<0).any() or (a>2**60).any():
        raise ValueError('capacities must be nonnegative integers <= 2**60')
    return np.ascontiguousarray(a,dtype=np.int64)

def solve(source_capacity,sink_capacity,edge_weights,reverse_weights=None):
    """Solve 4-connected 2D or 6-connected 3D directed regular-grid mincut.

    Each axis weight array has the input shape with that axis reduced by one.
    Omitted reverse_weights use the forward weights symmetrically.
    This backend is opt-in at build time and currently single-worker.
    """
    source=_capacity(source_capacity);sink=_capacity(sink_capacity)
    fw=[_capacity(x) for x in edge_weights]
    bw=fw if reverse_weights is None else [_capacity(x) for x in reverse_weights]
    start=perf_counter()
    labels,flow=_region_push_relabel.solve(source,sink,fw,bw)
    return OptimizationResult(labels=labels,energy=flow,method='region_push_relabel',
                              elapsed_time=perf_counter()-start,lower_bound=flow)

__all__=['solve']
