"""验证 LKH 对称与非对称路径及整数边界。"""
import importlib.util
import os
import numpy as np
import pytest

if importlib.util.find_spec("sindre_bind.optimization._lkh") is None:
    if os.environ.get("SINDRE_REQUIRE_LKH") == "1":
        raise RuntimeError("required LKH native extension is missing")
    pytest.skip("LKH research sources not staged", allow_module_level=True)

from sindre_bind.optimization import lkh

def test_tsp_and_atsp():
    """验证已知最优小规模路径。"""
    for matrix, cost in [
        ([[0,2,3,2],[2,0,2,3],[3,2,0,2],[2,3,2,0]], 8),
        ([[0,1,9],[9,0,1],[1,9,0]], 3),
    ]:
        d = np.array(matrix)
        tour = lkh.solve_tsp(d, runs=1)
        assert tour[0] == tour[-1]
        np.testing.assert_array_equal(np.sort(tour[:-1]), np.arange(len(d)))
        assert d[tour[:-1],tour[1:]].sum() == cost

@pytest.mark.parametrize("bad", [
    [[0,1],[1,0]], [[0,1,2],[1,0,2]], [[0,1,2],[1,0,-1],[2,1,0]],
    [[0,2**40,2],[1,0,2],[2,1,0]], [[0.,1.,2.],[1.,0.,2.],[2.,1.,0.]],
    [[1,1,2],[1,0,2],[2,1,0]],
])
def test_bad_matrix(bad):
    """验证非法代价矩阵被拒绝。

    Args:
        bad: 非法矩阵。
    """
    with pytest.raises(ValueError):
        lkh.solve_tsp(bad)

def test_repeat():
    """验证重复求解。"""
    for _ in range(100):
        test_tsp_and_atsp()

@pytest.mark.parametrize("matrix", [
    [[0,0,0],[0,0,0],[0,0,0]],
    [[0,0,1],[2,0,0],[0,3,0]],
    [[0,1,9],[9,0,1],[1,9,0]],
    [[0,1000000,999999],[1000000,0,1],[999999,1,0]],
])
def test_alpha_sentinel_and_costs(matrix):
    """穷举对照小规模路径，覆盖 alpha 哨兵和高代价。

    Args:
        matrix: 待验证的整数矩阵。
    """
    import itertools
    d = np.asarray(matrix, dtype=np.int64)
    exact = min(sum(d[p[i],p[(i+1)%len(p)]] for i in range(len(p)))
                for p in itertools.permutations(range(len(d))))
    tour = lkh.solve_tsp(d, runs=1)
    assert tour[0] == tour[-1]
    np.testing.assert_array_equal(np.sort(tour[:-1]), np.arange(len(d)))
    assert d[tour[:-1],tour[1:]].sum() == exact
