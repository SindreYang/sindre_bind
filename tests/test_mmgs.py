"""MMGS 曲面重网格化、特征约束和低内存安全测试。"""
import numpy as np
import pytest
from sindre_bind.geometry import mmgs


@pytest.fixture
def patch():
    """生成规则平面三角网格。
    
    Returns:
        顶点和三角面数组。
    """
    n=9
    x,y=np.meshgrid(np.linspace(0,1,n),np.linspace(0,1,n))
    v=np.column_stack((x.ravel(),y.ravel(),np.zeros(n*n)))
    i=np.arange(n*n).reshape(n,n)[:-1,:-1].ravel()
    f=np.vstack((np.column_stack((i,i+1,i+n+1)),np.column_stack((i,i+n+1,i+n))))
    return v,f


def check_result(v,f):
    """检查输出数组、有限坐标与索引。
    
    Args:
        v: 顶点数组。
        f: 三角面数组。
    """
    assert v.ndim==f.ndim==2 and v.shape[1]==f.shape[1]==3
    assert len(v)>0 and len(f)>0 and np.isfinite(v).all()
    assert f.min()>=0 and f.max()<len(v)
    assert np.max(np.abs(v[:,2]))<1e-8


def test_remesh_and_fixed_corner(patch):
    """验证重网格化和固定顶点。
    
    Args:
        patch: 平面测试网格。
    """
    v,f=patch
    before=v.copy(),f.copy()
    a,b=mmgs.remesh(v,f,hmin=.06,hmax=.25,hausd=.005,
                    fixed_vertices=[0],feature_edges=[[0,1]],required_edges=[[0,1]])
    check_result(a,b)
    assert np.min(np.linalg.norm(a-v[0],axis=1))<1e-10
    assert np.min(np.linalg.norm(a-v[1],axis=1))<1e-10
    np.testing.assert_array_equal(v,before[0]);np.testing.assert_array_equal(f,before[1])


@pytest.mark.parametrize("tensor",[False,True])
def test_metric(patch,tensor):
    """验证标量及张量度量场。
    
    Args:
        patch: 平面测试网格。
        tensor: 是否使用张量度量。
    """
    v,f=patch
    metric=np.tile([100.,0.,0.,25.,0.,100.],(len(v),1)) if tensor else np.full(len(v),.15)
    a,b=mmgs.remesh(v,f,metric=metric,hmin=.04,hmax=.3,hausd=.005)
    check_result(a,b)


@pytest.mark.parametrize("kind",["index","float_index","duplicate","nan","edge","tensor","size","bounds"])
def test_bad_input(patch,kind):
    """验证异常输入正常报错。
    
    Args:
        patch: 平面测试网格。
        kind: 非法输入类型。
    """
    v,f=patch;kw={}
    if kind=="index": f[0,0]=2**32
    elif kind=="float_index": f=f.astype(float)
    elif kind=="duplicate": f[0,0]=f[0,1]
    elif kind=="nan": v[0,0]=np.nan
    elif kind=="edge": kw["required_edges"]=[[0,len(v)-1]]
    elif kind=="tensor": kw["metric"]=np.zeros((len(v),6))
    elif kind=="size": kw["metric"]=np.full(len(v),-1.)
    elif kind=="bounds": kw.update(hmin=.5,hmax=.1)
    with pytest.raises(ValueError):
        mmgs.remesh(v,f,**kw)


def test_repeat_and_host_signal_in_subprocess():
    """隔离验证重复调用及宿主信号处理器。"""
    import subprocess,sys
    code = """
'''独立验证 MMGS 调用不会改变宿主信号处理器。'''
import numpy as np, signal, os
from sindre_bind.geometry import mmgs
n=7
x,y=np.meshgrid(np.linspace(0,1,n),np.linspace(0,1,n))
v=np.column_stack((x.ravel(),y.ravel(),np.zeros(n*n)))
i=np.arange(n*n).reshape(n,n)[:-1,:-1].ravel()
f=np.vstack((np.column_stack((i,i+1,i+n+1)),np.column_stack((i,i+n+1,i+n))))
def handler(sig,frame):
    '''保留宿主信号处理器。

    Args:
        sig: 信号编号。
        frame: 当前调用帧。
    '''
    pass
signal.signal(signal.SIGTERM,handler)
for _ in range(20):
    a,b=mmgs.remesh(v,f,hmin=.08,hmax=.3,hausd=.01,memory_mb=64)
    assert len(a) and len(b)
if os.name=='posix':
    os.kill(os.getpid(),signal.SIGTERM)
print("MMGS_REPEAT_OK")
"""
    r=subprocess.run([sys.executable,"-X","faulthandler","-c",code],
                     capture_output=True,text=True,timeout=90)
    assert r.returncode==0,r.stdout+r.stderr
    assert "MMGS_REPEAT_OK" in r.stdout


def test_sharp_fold_preserves_ridge(patch):
    """验证折面锐边保留。
    
    Args:
        patch: 平面测试网格。
    """
    v,f=patch
    # Two planar half patches meeting at a sharp ridge along x=.5.
    v[:,2]=np.abs(v[:,0]-.5)
    ridge=np.flatnonzero(v[:,0]==.5)
    edges=np.column_stack((ridge[:-1],ridge[1:]))
    a,b=mmgs.remesh(v,f,hmin=.06,hmax=.22,hausd=.005,
                    feature_edges=edges,fixed_vertices=ridge[[0,-1]])
    assert np.isfinite(a).all() and b.min()>=0 and b.max()<len(a)
    for point in v[ridge[[0,-1]]]:
        assert np.min(np.linalg.norm(a-point,axis=1))<1e-9
    # Surface must remain close to either original plane.
    assert np.max(np.abs(a[:,2]-np.abs(a[:,0]-.5)))<.015


@pytest.mark.parametrize("scenario",["degenerate","grid","threads"])
def test_stress_subprocess(scenario,capsys):
    """隔离执行异常网格、规模或多线程压力测试。
    
    Args:
        scenario: 压力测试场景。
        capsys: pytest 输出捕获工具。
    """
    import os,subprocess,sys
    code = r"""
'''独立执行 MMGS 网格、线程及异常输入压力测试。'''
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from sindre_bind.geometry import mmgs

def grid(n):
    '''创建规则曲面网格。

    Args:
        n: 每轴网格顶点数。

    Returns:
        顶点和三角面数组。
    '''
    x,y=np.meshgrid(np.linspace(0,1,n),np.linspace(0,1,n))
    v=np.column_stack((x.ravel(),y.ravel(),.08*np.sin(x.ravel()*5)*np.cos(y.ravel()*5)))
    i=np.arange(n*n).reshape(n,n)[:-1,:-1].ravel()
    f=np.vstack((np.column_stack((i,i+1,i+n+1)),np.column_stack((i,i+n+1,i+n))))
    return v,f

def verify(a,b):
    '''校验输出网格的形状、坐标和面索引。

    Args:
        a: 顶点数组。
        b: 三角面数组。
    '''
    assert a.ndim==b.ndim==2 and a.shape[1]==b.shape[1]==3
    assert len(a)>0 and len(b)>0 and np.isfinite(a).all()
    assert b.min()>=0 and b.max()<len(a)
    assert np.all(b[:,0]!=b[:,1]) and np.all(b[:,1]!=b[:,2]) and np.all(b[:,2]!=b[:,0])

def good(i=0):
    '''执行一次有效网格重网格化并验证结果。

    Args:
        i: 用于坐标偏移的调用编号。
    '''
    v,f=grid(9)
    v[:,0]+=i%3
    a,b=mmgs.remesh(v,f,hmin=.06,hmax=.25,hausd=.008,memory_mb=64)
    verify(a,b)

start=time.perf_counter()
scenario=sys.argv[1]
if scenario=="degenerate":
    errors=0
    for seed in range(18):
        rng=np.random.default_rng(seed)
        v,f=grid(5)
        v=v@rng.normal(size=(3,3))
        kind=seed%6
        if kind==0: v[1]=v[0]
        elif kind==1: v[6]=(v[0]+v[1])/2
        elif kind==2: f=np.vstack((f,f[0]))
        elif kind==3: f[0]=f[0,::-1]
        elif kind==4: f=f[1:]
        else: f=np.vstack((f,[0,1,24]))
        f=f[rng.permutation(len(f))]
        print("seed",seed,flush=True)
        try:
            a,b=mmgs.remesh(v,f,hmin=.03,hmax=.4,hausd=.01,memory_mb=64)
        except (RuntimeError,ValueError):
            errors+=1
        else:
            verify(a,b)
        good(seed)
    report={"cases":18,"controlled_errors":errors}
elif scenario=="threads":
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(good,range(40)))
    report={"threads":4,"calls":40}
else:
    v,f=grid(225)
    a,b=mmgs.remesh(v,f,hmin=.004,hmax=.025,hausd=.001,memory_mb=512)
    verify(a,b)
    report={"input_faces":len(f),"output_faces":len(b)}
report["seconds"]=round(time.perf_counter()-start,3)
print("MMGS_STRESS "+json.dumps(report),flush=True)
"""
    # Keep the larger case out of the ASan job to avoid runner memory exhaustion.
    if scenario=="grid" and os.environ.get("ASAN_OPTIONS"):
        pytest.skip("Large mesh stress is covered by release builds")
    result=subprocess.run([sys.executable,"-X","faulthandler","-c",code,scenario],
                          capture_output=True,text=True,errors="replace",timeout=110)
    assert result.returncode==0,(result.stdout+result.stderr)[-16000:]
    reports=[line for line in result.stdout.splitlines() if line.startswith("MMGS_STRESS ")]
    assert reports,result.stdout[-4000:]
    with capsys.disabled():
        print(reports[-1],flush=True)


@pytest.mark.parametrize("budget",[64,96])
def test_low_memory_refinement_subprocess(budget,capsys):
    """验证低内存安全退出及后续恢复。
    
    Args:
        budget: 内存预算，MB。
        capsys: pytest 输出捕获工具。
    """
    import subprocess,sys
    code=r"""
import sys
import numpy as np
from sindre_bind.geometry import mmgs
n=75
x,y=np.meshgrid(np.linspace(0,1,n),np.linspace(0,1,n))
v=np.column_stack((x.ravel(),y.ravel(),.1*np.sin(x.ravel()*7)*np.cos(y.ravel()*7)))
i=np.arange(n*n).reshape(n,n)[:-1,:-1].ravel()
f=np.vstack((np.column_stack((i,i+1,i+n+1)),np.column_stack((i,i+n+1,i+n))))
try:
    a,b=mmgs.remesh(v,f,hmin=.001,hmax=.003,hausd=.0005,
                    anisotropic=True,memory_mb=int(sys.argv[1]))
    assert len(a) and len(b) and np.isfinite(a).all() and b.min()>=0 and b.max()<len(a)
except (ValueError,RuntimeError) as e:
    print("CONTROLLED_FAILURE",str(e),flush=True)
# A later independent call must still work after the failed allocation.
a,b=mmgs.remesh(v,f,hmin=.04,hmax=.1,hausd=.005,memory_mb=64)
assert len(a) and len(b) and np.isfinite(a).all()
print("MMGS_LOW_MEMORY_OK",flush=True)
"""
    r=subprocess.run([sys.executable,"-X","faulthandler","-c",code,str(budget)],
                     capture_output=True,text=True,errors="replace",timeout=120)
    assert r.returncode==0,(r.stdout+r.stderr)[-12000:]
    assert "MMGS_LOW_MEMORY_OK" in r.stdout
    with capsys.disabled():
        print(f"MMGS_LOW_MEMORY budget={budget} outcome={'controlled_error' if 'CONTROLLED_FAILURE' in r.stdout else 'success'}",flush=True)
