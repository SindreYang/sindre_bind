"""基于固定 LKH-3.0.8 的 TSP/ATSP 整数距离矩阵求解。

原生求解器使用进程级状态，因此保留 GIL 并串行调用。
公开接口不接受任意 TSPLIB 文本。
"""
import operator
import numpy as np

from . import _lkh

def solve_tsp(distances, *, runs=10):
    """求解非负整数距离矩阵的闭合旅行商路径。

    Args:
        distances: (N, N) 整数距离矩阵，N 为 3 至 20000，对角为零。
            支持对称与非对称矩阵；浮点代价须由调用方显式缩放取整。
        runs: 原生搜索重复次数，正整数，默认 10。

    Returns:
        长度 N+1 的 int64 零基闭合路径，首尾相同。

    Raises:
        ValueError: 矩阵形状、距离范围或搜索次数非法。
        TypeError: runs 不是整数。
        RuntimeError: 原生求解失败或返回非法路径。

    Notes:
        代价上限保护 LKH 有符号整数计算及 ATSP 变换。
        启发式搜索不保证所有输入的全局最优解。
    """
    if isinstance(runs, (bool, np.bool_)):
        raise ValueError("runs must be a positive integer")
    runs = operator.index(runs)
    if not 1 <= runs < 2**31-1:
        raise ValueError("runs out of range")
    d = np.asarray(distances)
    if d.ndim != 2 or d.shape[0] != d.shape[1] or d.shape[0] < 3:
        raise ValueError("expected a square matrix with at least three nodes")
    n = len(d)
    if n > 20000:
        raise ValueError("matrix exceeds upstream dimension limit")
    if d.dtype.kind not in "iu":
        raise ValueError("costs must be integers; scale floating costs explicitly")
    if d.min() < 0 or d.max() > (2**31-1)//(400*n):
        raise ValueError("costs exceed safe native integer range")
    if np.any(np.diag(d) != 0):
        raise ValueError("diagonal costs must be zero")
    d = np.ascontiguousarray(d, dtype=np.int64)
    kind = "TSP" if np.array_equal(d, d.T) else "ATSP"
    params = f"RUNS = {runs}\nPROBLEM_FILE = :stdin:\nTRACE_LEVEL = 0\n"
    header = f"TYPE : {kind}\nDIMENSION : {n}\nEDGE_WEIGHT_TYPE : EXPLICIT\nEDGE_WEIGHT_FORMAT : FULL_MATRIX\nEDGE_WEIGHT_SECTION\n"
    problem = header + "\n".join(" ".join(map(str, row)) for row in d) + "\nEOF\n"
    tour = np.asarray(_lkh.solve_problem(params, problem), dtype=np.int64) - 1
    if tour.shape != (n,) or not np.array_equal(np.sort(tour), np.arange(n)):
        raise RuntimeError("LKH returned an invalid tour")
    return np.concatenate((tour, tour[:1]))
