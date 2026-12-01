"""Run each backend in a subprocess; a native abort, hang or bad result fails CI."""
import concurrent.futures
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest

V = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
F = np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]],dtype=np.int64)

def worker(name, i):
    if name == "densecrf":
        from sindre_bind.densecrf import DenseCRF
        rng=np.random.default_rng(i)
        x=DenseCRF(128,5)
        x.set_unary(rng.random((128,5),dtype=np.float32))
        x.add_features(rng.random((128,3),dtype=np.float32))
        q=x.inference(3)
        assert q.shape==(128,5) and np.isfinite(q).all()
        np.testing.assert_allclose(q.sum(axis=1),1,atol=1e-5)
    elif name=="lkh":
        from sindre_bind import lkh
        d=np.array([[0,2,3,2],[2,0,2,3],[3,2,0,2],[2,3,2,0]])
        t=lkh.solve_tsp(d,runs=1)
        assert t[0]==t[-1] and sorted(t[:-1])==list(range(4))
        assert d[t[:-1],t[1:]].sum()==8
    elif name=="xatlas":
        from sindre_bind import xatlas
        a,b,c=xatlas.parametrize(V,F)
        assert np.isfinite(c).all() and a.max()<len(V) and b.max()<len(a)
    elif name=="instant_meshes":
        from sindre_bind.instant_meshes import remesh
        a,b=remesh(V,F,target_vertex_count=50,posy=3,rosy=6,deterministic=True)
        assert np.isfinite(a).all() and b.min()>=0 and b.max()<len(a)

def defects(name):
    if name not in ("instant_meshes","xatlas"):
        return
    # Each case must yield valid arrays or a normal Python exception, not crash.
    if name == "xatlas":
        from sindre_bind import xatlas
    else:
        from sindre_bind import instant_meshes
    v=np.vstack((V,[[0.,-1.,0.],[0.,0.,-1.]]))
    cases=[(V,F[:3]),(V,np.vstack((F,F[0]))),
           (v,np.vstack((F,[[0,1,4],[0,1,5]]))),
           (V,np.array([[0,1,1]])),
           (np.vstack((V,V+0.2)),np.vstack((F,F+4)))]
    for a,b in cases:
        try:
            if name=="instant_meshes":
                u,f=instant_meshes.remesh(a,b,target_vertex_count=50,posy=3,rosy=6)
                assert np.isfinite(u).all() and f.min()>=0 and f.max()<len(u)
            else:
                m,f,u=xatlas.parametrize(a,b)
                assert np.isfinite(u).all() and m.max()<len(a) and f.max()<len(m)
        except (ValueError, RuntimeError, OverflowError):
            pass

def child(name):
    for i in range(100):
        worker(name,i)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda i:worker(name,i),range(40)))
    defects(name)

@pytest.mark.parametrize("name",["densecrf","lkh","xatlas","instant_meshes"])
def test_isolated(name):
    if importlib.util.find_spec("sindre_bind._"+name) is None:
        if os.environ.get("SINDRE_REQUIRE_CLASSICS")=="1":
            pytest.fail("required backend is missing: "+name)
        pytest.skip("backend not staged")
    subprocess.run([sys.executable,"-X","faulthandler",str(Path(__file__).resolve()),name],
                   check=True,timeout=600)

if __name__=="__main__":
    child(sys.argv[1])
