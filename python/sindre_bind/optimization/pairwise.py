"""离散成对能量最小化的统一接口。"""
from dataclasses import dataclass
from time import perf_counter

import numpy as np


@dataclass(frozen=True)
class OptimizationResult:
    """保存完整优化结果及可用的后端指标。
    
    Attributes:
        labels: 节点标签数组。
        energy: 原始目标能量。
        method: 求解器名称。
        elapsed_time: 耗时，秒。
        lower_bound: 能量下界，未提供时 None。
        iterations: 迭代次数，未提供时 None。
        converged: 收敛状态，未提供时 None。
    
    Notes:
        能量按原始代价计算，不构成最优性证明。
    """
    labels: np.ndarray
    energy: float
    method: str
    elapsed_time: float
    lower_bound: float | None = None
    iterations: int | None = None
    converged: bool | None = None


class GraphCut:
    """统一离散成对优化问题。
    
    Attributes:
        unary_cost: 一元代价数组。
        edges: 图边数组。
        edge_weights: 边权数组。
        pairwise_cost: 成对代价表或 None。
    
    Notes:
        支持 GCO、TRW-S、QPBO、LSA-TR 和 SRMP，不自动切换求解器。
    """
    def __init__(self, unary_cost, edges, edge_weights, pairwise_cost=None):
        """保存待优化的图与代价数组。
        
        Args:
            unary_cost: (N, K) 一元代价。
            edges: (M, 2) 图边。
            edge_weights: (M,) 边权。
            pairwise_cost: 成对代价表，None 表示默认 Potts。
        """
        self.unary_cost = np.asarray(unary_cost)
        self.edges = np.asarray(edges)
        self.edge_weights = np.asarray(edge_weights)
        self.pairwise_cost = None if pairwise_cost is None else np.asarray(pairwise_cost)

    def solve(self, method='gco', *, algorithm=None, n_iter=-1,
              init_labels=None, down_weight_factor=None, tolerance=None):
        """调用指定后端求解成对能量问题。
        
        Args:
            method: 求解器名称。
            algorithm: 后端支持的算法。
            n_iter: 迭代限制，-1 使用后端默认约定。
            init_labels: 可选初始标签。
            down_weight_factor: GCO 代价缩放因子。
            tolerance: 支持该参数的后端的收敛容差。
        
        Returns:
            优化结果；QPBO 可返回含未确定标签的 QPBOResult。
        
        Raises:
            ValueError: 后端或参数组合不支持、输入无效时。
        
        Notes:
            不自动更换后端。
        """
        if method == 'srmp':
            if algorithm not in (None, 'srmp') or init_labels is not None or down_weight_factor is not None:
                raise ValueError('SRMP does not support GCO options')
            from . import srmp
            return srmp.solve_pairwise(self.unary_cost, self.edges, self.edge_weights,
                self.pairwise_cost, max_iterations=100 if n_iter==-1 else n_iter,
                tolerance=1e-8 if tolerance is None else tolerance)
        if method == 'lsa_tr':
            if algorithm not in (None,'lsa_tr') or down_weight_factor is not None:
                raise ValueError('LSA-TR does not support GCO options')
            from . import lsa_tr
            return lsa_tr.solve(self.unary_cost,self.edges,self.edge_weights,self.pairwise_cost,
                                init_labels=init_labels,max_iterations=100 if n_iter==-1 else n_iter,
                                tolerance=1e-8 if tolerance is None else tolerance)
        if method == 'qpbo':
            if algorithm not in (None, 'qpbo') or n_iter != -1 or init_labels is not None or down_weight_factor is not None or tolerance is not None:
                raise ValueError('QPBO does not support iteration or GCO/TRW-S options')
            from . import qpbo
            return qpbo.solve(self.unary_cost, self.edges, self.edge_weights, self.pairwise_cost)
        if method == 'trws':
            if algorithm not in (None, 'trws') or init_labels is not None or down_weight_factor is not None:
                raise ValueError('TRW-S does not support GCO algorithm, init_labels or down_weight_factor options')
            from . import trws
            return trws.solve(self.unary_cost, self.edges, self.edge_weights,
                              self.pairwise_cost, max_iterations=100 if n_iter == -1 else n_iter,
                              tolerance=1e-8 if tolerance is None else tolerance)
        if method != 'gco':
            raise ValueError(f'Unsupported solver: {method!r}. Available: gco, trws, qpbo, lsa_tr, srmp')
        if tolerance is not None:
            raise ValueError('GCO does not support tolerance')
        algorithm = 'expansion' if algorithm is None else algorithm
        from . import gco
        start = perf_counter()
        labels = gco.cut_general_graph(
            self.edges, self.edge_weights, self.unary_cost, self.pairwise_cost,
            n_iter=n_iter, algorithm=algorithm, init_labels=init_labels,
            down_weight_factor=down_weight_factor,
        )
        elapsed = perf_counter() - start
        a, b = self.edges[:, 0], self.edges[:, 1]
        costs = self.unary_cost[np.arange(len(labels)), labels].astype(np.float64)
        if self.pairwise_cost is None:
            smooth = labels[a] != labels[b]
        else:
            smooth = self.pairwise_cost[labels[a], labels[b]]
        energy = float(np.sum(costs, dtype=np.float64) +
                       np.sum(self.edge_weights.astype(np.float64) * smooth,
                              dtype=np.float64))
        return OptimizationResult(labels=labels, energy=energy, method=method,
                                  elapsed_time=elapsed)
