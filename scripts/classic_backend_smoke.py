"""Run source-built upstream smoke tests in an isolated child process."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

def check(name):
    import numpy as np
    v = np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]], dtype=np.float32)
    f = np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]], dtype=np.int32)

    def rejects(fn):
        try:
            fn()
        except (ValueError, RuntimeError, OverflowError):
            return
        raise AssertionError("Expected invalid input rejection")

    if name == "densecrf":
        from pydensecrf.densecrf import DenseCRF
        rejects(lambda: DenseCRF(0, 2))
        for _ in range(20):
            c = DenseCRF(4, 2)
            u = np.array([[0,1,1,0],[1,0,0,1]], dtype=np.float32)
            c.setUnaryEnergy(u)
            rejects(lambda: c.addPairwiseEnergy(np.full((3,4), np.nan, np.float32), 1))
            c.addPairwiseEnergy(np.ascontiguousarray(v.T), 1)
            q = np.asarray(c.inference(2))
            assert q.shape == (2,4) and np.isfinite(q).all()
            np.testing.assert_allclose(q.sum(axis=0), 1, atol=1e-5)
    elif name == "xatlas":
        import xatlas
        rejects(lambda: xatlas.parametrize(v[:0], f[:0]))
        rejects(lambda: xatlas.parametrize(v, np.array([[0,1,9]], dtype=np.uint32)))
        for _ in range(20):
            mapping, indices, uv = xatlas.parametrize(v, f)
            assert len(mapping) == len(uv) and len(indices) == len(f)
            assert np.isfinite(uv).all() and mapping.max() < len(v)
            assert indices.max() < len(mapping)
    elif name == "instant_meshes":
        import pyinstantmeshes
        rejects(lambda: pyinstantmeshes.remesh(v, np.array([[0,1,-1]],dtype=np.int32)))
        rejects(lambda: pyinstantmeshes.remesh(v, np.array([[0,1,1]],dtype=np.int32)))
        for _ in range(3):
            a,b = pyinstantmeshes.remesh(v,f,target_vertex_count=50, posy=3, rosy=6, deterministic=True)
            assert a.ndim == b.ndim == 2 and a.shape[1] == 3 and b.shape[1] == 3
            assert len(a) and len(b) and np.isfinite(a).all()
            assert b.min() >= 0 and b.max() < len(a)
    elif name == "lkh":
        import elkai
        for _ in range(20):
            tour = elkai.DistanceMatrix([[0,2,3,2],[2,0,2,3],[3,2,0,2],[2,3,2,0]]).solve_tsp(runs=1)
            assert len(tour) == 5 and tour[0] == tour[-1]
            assert sorted(tour[:-1]) == [0,1,2,3]
    else:
        raise ValueError(name)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("backend", choices=["densecrf","instant_meshes","xatlas","lkh"])
    p.add_argument("--child", action="store_true")
    p.add_argument("--timeout", type=int, default=120)
    a = p.parse_args()
    if a.child:
        check(a.backend)
    else:
        with tempfile.TemporaryDirectory(prefix="sindre-classic-") as temp:
            env = dict(os.environ, TMPDIR=temp, TEMP=temp, TMP=temp)
            subprocess.run([sys.executable, "-X", "faulthandler",
                            str(Path(__file__).resolve()), a.backend, "--child"],
                           cwd=temp, env=env, timeout=a.timeout, check=True)
if __name__ == "__main__":
    main()
