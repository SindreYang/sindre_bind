"""Shared interface for discrete pairwise energy minimization."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np


@dataclass(frozen=True)
class OptimizationResult:
    """Result of optimization; unavailable backend metrics remain None.

    energy is evaluated on the original input costs, not the solver's
    quantized internal objective. It is not an optimality certificate.
    """
    labels: np.ndarray
    energy: float
    method: str
    elapsed_time: float
    lower_bound: float | None = None
    iterations: int | None = None
    converged: bool | None = None


class GraphCut:
    """Pairwise discrete energy problem, with GCO and TRW-S backends.

    Other optimization problem classes (e.g. higher-order factors) should
    expose their own appropriate interfaces. No automatic solver fallback.
    """
    def __init__(self, unary_cost, edges, edge_weights, pairwise_cost=None):
        self.unary_cost = np.asarray(unary_cost)
        self.edges = np.asarray(edges)
        self.edge_weights = np.asarray(edge_weights)
        self.pairwise_cost = None if pairwise_cost is None else np.asarray(pairwise_cost)

    def solve(self, method='gco', *, algorithm=None, n_iter=-1,
              init_labels=None, down_weight_factor=None, tolerance=None):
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
