"""SRMP 高阶因子离散能量最小化。"""
from time import perf_counter
import numpy as np
from ..pairwise import OptimizationResult
from . import _srmp

def solve(unary_cost, factors=(), *, max_iterations=100, tolerance=1e-8):
    """求解含一元及稠密高阶因子的离散能量。
    
    Args:
        unary_cost: (N, K) 一元代价，所有节点共享标签数。
        factors: (节点索引, 代价张量) 序列，张量轴顺序对应节点，因子阶数 2 至 20。
        max_iterations: 正整数迭代上限。
        tolerance: 收敛容差。
    
    Returns:
        包含完整近似标签、原始能量和下界的 OptimizationResult。
    
    Raises:
        ValueError: 数组、索引或参数不符合要求时。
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
    """通过批量原生入口求解成对能量。
    
    Args:
        unary_cost: (N, K) 一元代价。
        edges: (M, 2) 零基整数边。
        edge_weights: (M,) 边权。
        pairwise_cost: (K, K) 代价表，默认 Potts。
        max_iterations: 正整数迭代上限。
        tolerance: 收敛容差。
    
    Returns:
        包含近似标签、原始能量及下界的 OptimizationResult。
    
    Raises:
        ValueError: 数组、索引或参数不符合要求时。
    
    Notes:
        稠密代价受元素总量预算限制。
    """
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
