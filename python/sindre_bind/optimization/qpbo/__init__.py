"""二次伪布尔优化，支持部分标签结果。"""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from . import _qpbo

@dataclass(frozen=True)
class QPBOResult:
    """保存 QPBO 部分或完整解。
    
    Attributes:
        labels: 节点标签。
        energy: 完整解的能量，否则 None。
        lower_bound: 能量下界。
        elapsed_time: 耗时，秒。
        method: 求解器名称。
    
    Notes:
        未确定标签用 -1 表示。
    """
    labels: np.ndarray
    energy: float | None
    lower_bound: float
    elapsed_time: float
    method: str = 'qpbo'

    @property
    def complete(self):
        """判断所有节点标签是否已确定。
        
        Returns:
            全部确定时为 True。
        """
        return bool(np.all(self.labels >= 0))

from .._binary import prepare_binary

def solve(unary_cost,edges,edge_weights=None,pairwise_cost=None,*,weak=True):
    """使用 QPBO 求解二值能量。
    
    Args:
        unary_cost: (N, 2) 一元代价。
        edges: (M, 2) 零基边，端点递增。
        edge_weights: (M,) 边权，默认全一。
        pairwise_cost: (2, 2) 或 (M, 2, 2) 成对代价，默认 Potts。
        weak: 是否计算弱持久性标签。
    
    Returns:
        QPBOResult；未知标签为 -1，部分解的 energy 为 None。
    
    Raises:
        ValueError: 数组、索引或参数不符合要求时。
    """
    u,e,p=prepare_binary(unary_cost,edges,edge_weights,pairwise_cost)
    m=len(e)
    start=perf_counter()
    labels,bound=_qpbo.solve(u,e,p,bool(weak))
    energy=None
    if np.all(labels>=0):
        energy=float(u[np.arange(len(u)),labels].sum()+p[np.arange(m),labels[e[:,0]],labels[e[:,1]]].sum())
    return QPBOResult(labels,energy,bound,perf_counter()-start)

__all__=['QPBOResult','solve']
