"""统一优化接口及惰性加载测试。"""
import subprocess
import sys

import numpy as np
import pytest


def test_canonical_import():
    """验证唯一优化入口及旧路径已移除。"""
    subprocess.run([sys.executable, '-c', """
import importlib.util
from sindre_bind.optimization import GCO, gco
assert GCO is gco.GCO
assert importlib.util.find_spec('sindre_bind.gco') is None
"""], check=True)


def test_lazy_import():
    """验证按需加载。"""
    subprocess.run([sys.executable, '-c', """
import sys
from sindre_bind import optimization
assert 'sindre_bind.optimization.gco' not in sys.modules
from sindre_bind.optimization import GraphCut
assert 'sindre_bind.optimization.gco' not in sys.modules
assert 'sindre_bind.geometry.meshfix' not in sys.modules
"""], check=True)


@pytest.mark.parametrize('algorithm', ['expansion', 'swap'])
@pytest.mark.parametrize('explicit_smooth', [True, False])
def test_pairwise_result(algorithm, explicit_smooth):
    """验证统一成对优化结果。
    
    Args:
        algorithm: 待测算法。
        explicit_smooth: 是否指定平滑矩阵。
    """
    from sindre_bind.optimization import GraphCut, gco
    unary = np.array([[0.25, 4], [4, 0.5]])
    edges = np.array([[0, 1]])
    weights = np.array([0.5])
    smooth = np.array([[0, 1], [1, 0]]) if explicit_smooth else None
    result = GraphCut(unary, edges, weights, smooth).solve(algorithm=algorithm)
    assert np.array_equal(result.labels, gco.cut_general_graph(edges, weights, unary, smooth, algorithm=algorithm))
    assert result.labels.tolist() == [0, 1]
    assert result.energy == pytest.approx(1.25)
    assert result.elapsed_time >= 0
    assert result.method == 'gco'
    assert result.lower_bound is result.iterations is result.converged is None


def test_empty_edges_and_unsupported_solver():
    """验证空边及未知求解器。"""
    from sindre_bind.optimization import GraphCut
    problem = GraphCut([[0, 3]], np.empty((0, 2), int), np.empty(0, int))
    assert problem.solve().labels.tolist() == [0]
    with pytest.raises(ValueError, match='Unsupported solver'):
        problem.solve(method='unknown')
