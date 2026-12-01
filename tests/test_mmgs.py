import numpy as np
import pytest
from sindre_bind import mmgs


@pytest.fixture
def patch():
    n=9
    x,y=np.meshgrid(np.linspace(0,1,n),np.linspace(0,1,n))
    v=np.column_stack((x.ravel(),y.ravel(),np.zeros(n*n)))
    i=np.arange(n*n).reshape(n,n)[:-1,:-1].ravel()
    f=np.vstack((np.column_stack((i,i+1,i+n+1)),np.column_stack((i,i+n+1,i+n))))
    return v,f


def check_result(v,f):
    assert v.ndim==f.ndim==2 and v.shape[1]==f.shape[1]==3
    assert len(v)>0 and len(f)>0 and np.isfinite(v).all()
    assert f.min()>=0 and f.max()<len(v)
    assert np.max(np.abs(v[:,2]))<1e-8


def test_remesh_and_fixed_corner(patch):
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
    v,f=patch
    metric=np.tile([100.,0.,0.,25.,0.,100.],(len(v),1)) if tensor else np.full(len(v),.15)
    a,b=mmgs.remesh(v,f,metric=metric,hmin=.04,hmax=.3,hausd=.005)
    check_result(a,b)


@pytest.mark.parametrize("kind",["index","float_index","duplicate","nan","edge","tensor","size","bounds"])
def test_bad_input(patch,kind):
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
    import subprocess,sys
    code = """
import numpy as np, signal, os
from sindre_bind import mmgs
n=7
x,y=np.meshgrid(np.linspace(0,1,n),np.linspace(0,1,n))
v=np.column_stack((x.ravel(),y.ravel(),np.zeros(n*n)))
i=np.arange(n*n).reshape(n,n)[:-1,:-1].ravel()
f=np.vstack((np.column_stack((i,i+1,i+n+1)),np.column_stack((i,i+n+1,i+n))))
def handler(sig,frame): pass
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
