"""二值能量求解器共享的输入校验与转换。"""
import numpy as np

def _real(x,name):
    """校验并转换有限实数数组。
    
    Args:
        x: 输入数组。
        name: 错误消息中的参数名。
    
    Returns:
        连续 float64 数组。
    
    Raises:
        ValueError: 存在非实数或非有限值时。
    """
    a=np.asarray(x)
    if a.dtype.kind not in 'iuf' or not np.isfinite(a).all():
        raise ValueError(f'{name} must contain finite real numbers')
    return np.ascontiguousarray(a,dtype=np.float64)

def prepare_binary(unary_cost,edges,edge_weights=None,pairwise_cost=None):
    """规范化二值一元代价、边与成对代价。
    
    Args:
        unary_cost: (N, 2) 一元代价。
        edges: (M, 2) 零基整数边，端点递增。
        edge_weights: (M,) 权重，默认全一。
        pairwise_cost: (2, 2) 或 (M, 2, 2) 代价表，默认 Potts。
    
    Returns:
        一元代价、边、乘权后的逐边成对代价三元组。
    
    Raises:
        ValueError: 数组形状、索引或数值无效时。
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
    return u,e,p
