"""SRMP discrete higher-order factor energy minimization."""
from time import perf_counter
import numpy as np
from ..pairwise import OptimizationResult
from . import _srmp

def solve(unary_cost, factors=(), *, max_iterations=100, tolerance=1e-8):
    """Minimize unary plus dense factor tables, with one shared label count.

    Each factor is (node_indices, costs), with one axis per index in the given
    order. Factor arity >= 2. Returns a complete approximate solution and bound.
    """
    u=np.ascontiguousarray(unary_cost,dtype=np.float64)
    if u.ndim!=2 or not 1<=u.shape[0]<=10_000_000 or not 2<=u.shape[1]<=4096:
        raise ValueError("unary_cost must be (N,K), K>=2")
    if not isinstance(max_iterations,(int,np.integer)) or isinstance(max_iterations,(bool,np.bool_)) or not 1<=max_iterations<=2**31-2:
        raise ValueError("max_iterations must be positive int32")
    scopes=[];tables=[]
    for nodes,cost in factors:
        s=np.asarray(nodes)
        if s.ndim!=1 or not 2<=s.size<=20 or s.dtype.kind not in 'iu' or np.any(s<0) or np.any(s>=len(u)) or len(set(s.tolist()))!=len(s):
            raise ValueError("Invalid factor indices")
        c=np.ascontiguousarray(cost,dtype=np.float64)
        if c.shape!=(u.shape[1],)*len(s):
            raise ValueError("Factor table shape must match its node labels")
        scopes.append(np.ascontiguousarray(s,dtype=np.int32));tables.append(c)
    start=perf_counter()
    labels,bound=_srmp.solve(u,scopes,[c.ravel() for c in tables],int(max_iterations),float(tolerance))
    energy=float(u[np.arange(len(labels)),labels].sum())+sum(float(c[tuple(labels[s])]) for s,c in zip(scopes,tables))
    return OptimizationResult(labels=labels,energy=energy,method='srmp',elapsed_time=perf_counter()-start,lower_bound=bound)

def solve_pairwise(unary_cost,edges,edge_weights,pairwise_cost=None,*,max_iterations=100,tolerance=1e-8):
    u=np.ascontiguousarray(unary_cost,dtype=np.float64)
    e=np.asarray(edges);w=np.ascontiguousarray(edge_weights,dtype=np.float64)
    if u.ndim!=2 or not 1<=u.shape[0]<=10_000_000 or not 2<=u.shape[1]<=4096:
        raise ValueError("unary_cost must be (N,K), K>=2")
    if e.ndim!=2 or e.shape[1]!=2 or e.dtype.kind not in 'iu' or w.shape!=(len(e),):
        raise ValueError("Invalid pairwise inputs")
    if np.any(e<0) or np.any(e>=len(u)) or np.any(e[:,0]==e[:,1]):
        raise ValueError("Invalid factor indices")
    if not isinstance(max_iterations,(int,np.integer)) or isinstance(max_iterations,(bool,np.bool_)) or not 1<=max_iterations<=2**31-2:
        raise ValueError("max_iterations must be positive int32")
    k=u.shape[1]
    if len(e)*k*k+u.size>20_000_000:raise ValueError("SRMP dense factor budget exceeded")
    p=(1-np.eye(k)) if pairwise_cost is None else np.ascontiguousarray(pairwise_cost,dtype=np.float64)
    if p.shape!=(k,k):raise ValueError("pairwise_cost must be (K,K)")
    e=np.ascontiguousarray(e,dtype=np.int32)
    start=perf_counter()
    labels,bound=_srmp.solve_pairwise(u,e,w,p,int(max_iterations),float(tolerance))
    energy=float(u[np.arange(len(labels)),labels].sum()+np.sum(w*p[labels[e[:,0]],labels[e[:,1]]],dtype=np.float64))
    return OptimizationResult(labels=labels,energy=energy,method='srmp',elapsed_time=perf_counter()-start,lower_bound=bound)

__all__=['solve','solve_pairwise']
