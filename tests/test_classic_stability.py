"""在独立进程测试四库重复调用、异常输入及线程调度。"""
import concurrent.futures
import faulthandler
import time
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
    """执行一次后端调用并校验结果。

    Args:
        name: 后端名称。
        i: 固定随机种子。
    """
    if name == "densecrf":
        from sindre_bind.optimization.densecrf import DenseCRF
        rng=np.random.default_rng(i)
        x=DenseCRF(128,5)
        x.set_unary(rng.random((128,5),dtype=np.float32))
        x.add_features(rng.random((128,3),dtype=np.float32))
        q=x.inference(3)
        assert q.shape==(128,5) and np.isfinite(q).all()
        np.testing.assert_allclose(q.sum(axis=1),1,atol=1e-5)
    elif name=="lkh":
        from sindre_bind.optimization import lkh
        d=np.array([[0,2,3,2],[2,0,2,3],[3,2,0,2],[2,3,2,0]])
        t=lkh.solve_tsp(d,runs=1)
        assert t[0]==t[-1] and sorted(t[:-1])==list(range(4))
        assert d[t[:-1],t[1:]].sum()==8
    elif name=="xatlas":
        from sindre_bind.geometry import xatlas
        a,b,c=xatlas.parametrize(V,F)
        assert np.isfinite(c).all() and a.max()<len(V) and b.max()<len(a)
    elif name=="instant_meshes":
        from sindre_bind.geometry.instant_meshes import remesh
        a,b=remesh(V,F,target_vertex_count=50,posy=3,rosy=6,deterministic=True)
        assert np.isfinite(a).all() and b.min()>=0 and b.max()<len(a)

def defects(name):
    """验证缺陷网格不引发原生崩溃。

    Args:
        name: 后端名称。
    """
    if name not in ("instant_meshes","xatlas"):
        return
    # Each case must yield valid arrays or a normal Python exception, not crash.
    if name == "xatlas":
        from sindre_bind.geometry import xatlas
    else:
        from sindre_bind.geometry import instant_meshes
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
    """执行顺序、线程池和缺陷输入压力测试。

    Args:
        name: 后端名称。
    """
    # ASan Debug has substantial overhead. Preserve the original workload,
    # but fail a stalled individual operation rather than only a total budget.
    watchdog = 120 if os.environ.get("SINDRE_CLASSIC_SANITIZED") == "1" else 60
    started = time.monotonic()
    for i in range(100):
        faulthandler.dump_traceback_later(watchdog, exit=True)
        try:
            worker(name,i)
        finally:
            faulthandler.cancel_dump_traceback_later()
        if (i+1)%10 == 0:
            print(f"{name}: sequential {i+1}/100, {time.monotonic()-started:.2f}s", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        # A watchdog outside the workers also works if a native call holds
        # the GIL; every completed future resets the progress deadline.
        faulthandler.dump_traceback_later(watchdog, exit=True)
        try:
            futures = [pool.submit(worker,name,i) for i in range(40)]
            for i,future in enumerate(concurrent.futures.as_completed(futures)):
                future.result()
                faulthandler.dump_traceback_later(watchdog, exit=True)
                if (i+1)%10 == 0:
                    print(f"{name}: threaded {i+1}/40, {time.monotonic()-started:.2f}s", flush=True)
        finally:
            faulthandler.cancel_dump_traceback_later()
    faulthandler.dump_traceback_later(watchdog, exit=True)
    try:
        defects(name)
    finally:
        faulthandler.cancel_dump_traceback_later()
    print(f"{name}: completed all stress cases in {time.monotonic()-started:.2f}s", flush=True)

@pytest.mark.parametrize("name",["densecrf","lkh","xatlas","instant_meshes"])
def test_isolated(name):
    """验证独立子进程正常完成压力测试。

    Args:
        name: 后端名称。
    """
    if importlib.util.find_spec("sindre_bind."+("geometry" if name in {"xatlas", "instant_meshes"} else "optimization")+"._"+name) is None:
        if os.environ.get("SINDRE_REQUIRE_CLASSICS")=="1":
            pytest.fail("required backend is missing: "+name)
        pytest.skip("backend not staged")
    total_timeout = 1800 if os.environ.get("SINDRE_CLASSIC_SANITIZED") == "1" else 600
    subprocess.run([sys.executable,"-X","faulthandler",str(Path(__file__).resolve()),name],
                   check=True,timeout=total_timeout)

if __name__=="__main__":
    child(sys.argv[1])
