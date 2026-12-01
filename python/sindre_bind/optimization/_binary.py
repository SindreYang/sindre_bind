"""Shared validation for native binary energy optimizers."""
import numpy as np

def _real(x,name):
    a=np.asarray(x)
    if a.dtype.kind not in 'iuf' or not np.isfinite(a).all():
        raise ValueError(f'{name} must contain finite real numbers')
    return np.ascontiguousarray(a,dtype=np.float64)

def prepare_binary(unary_cost,edges,edge_weights=None,pairwise_cost=None):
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
    return u,e,p
