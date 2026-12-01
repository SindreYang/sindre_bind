"""可选的规则网格最大流后端，源标签为 0，汇标签为 1。"""
from time import perf_counter
import numpy as np
from importlib import import_module
_region_push_relabel = import_module('._region_push_relabel', __name__)
from ..pairwise import OptimizationResult

def _capacity(value):
    """校验并转换整数容量。
    
    Args:
        value: 非负整数容量，不超过 2**60。
    
    Returns:
        连续 int64 数组。
    
    Raises:
        ValueError: 数组、索引或参数不符合要求时。
    """
    a=np.asarray(value)
    if a.dtype.kind not in 'iub' or (a<0).any() or (a>2**60).any():
        raise ValueError('capacities must be nonnegative integers <= 2**60')
    return np.ascontiguousarray(a,dtype=np.int64)

def solve(source_capacity,sink_capacity,edge_weights,reverse_weights=None):
    """求解二维四邻域或三维六邻域有向网格最小割。
    
    Args:
        source_capacity: 源端容量数组。
        sink_capacity: 汇端容量数组，与源端同形。
        edge_weights: 按轴排列的正向容量数组，各轴长度比输入少一。
        reverse_weights: 反向容量，默认与正向对称。
    
    Returns:
        包含标签、最大流及能量下界的 OptimizationResult。
    
    Raises:
        ValueError: 数组、索引或参数不符合要求时。
    
    Notes:
        构建时可选启用，当前为单工作线程。
    """
    source=_capacity(source_capacity);sink=_capacity(sink_capacity)
    fw=[_capacity(x) for x in edge_weights]
    bw=fw if reverse_weights is None else [_capacity(x) for x in reverse_weights]
    start=perf_counter()
    labels,flow=_region_push_relabel.solve(source,sink,fw,bw)
    return OptimizationResult(labels=labels,energy=flow,method='region_push_relabel',
                              elapsed_time=perf_counter()-start,lower_bound=flow)

__all__=['solve']
