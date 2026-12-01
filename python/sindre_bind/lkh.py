"""LKH-3.0.8 TSP/ATSP via the bundled, patched elkai C binding.

The native solver uses process-global state; retain the GIL and serialize calls.
Only validated integer distance matrices are accepted. No arbitrary TSPLIB text
is exposed publicly.
"""
import operator
import numpy as np

from . import _lkh

def solve_tsp(distances, *, runs=10):
    """Return a closed zero-based tour of a nonnegative integer cost matrix.

    Symmetric and asymmetric matrices are supported. Floating point costs
    must be scaled/rounded explicitly by the caller. The conservative cost
    limit protects LKH's signed integer arithmetic, including ATSP transforms.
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
