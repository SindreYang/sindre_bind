"""CPU 几何模块功能与异常边界回归测试。"""
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pytest
from sindre_bind.geometry import pymcubes as mc

def test_plane_and_spacing():
    """验证平面等值面与物理坐标转换。
    """
    x = np.broadcast_to(np.arange(4, dtype=np.float32)[:, None, None], (4, 5, 6))
    v, f = mc.marching_cubes(x, 1.5, spacing=(2, 3, 4), origin=(10, 0, 0))
    assert v.shape == (30, 3)
    assert f.shape == (40, 3)
    assert np.allclose(v[:, 0], 13)
    assert f.min() >= 0 and f.max() < len(v)
    assert np.allclose(v[:, 1].min(), 0) and np.allclose(v[:, 2].max(), 20)

def test_empty_surface():
    """验证无等值面时返回空数组。
    """
    v, f = mc.marching_cubes(np.zeros((3, 3, 3)), 1)
    assert v.shape == f.shape == (0, 3)

def test_sphere_and_concurrency():
    """验证球面几何和并发调用一致性。
    """
    x, y, z = np.ogrid[-8:9, -8:9, -8:9]
    vol = (x*x+y*y+z*z).astype(np.float32)
    ref = mc.marching_cubes(vol, 36.5)
    assert len(ref[1]) > 0
    with ThreadPoolExecutor(4) as pool:
        for v, f in pool.map(lambda _: mc.marching_cubes(vol, 36.5), range(8)):
            np.testing.assert_array_equal(v, ref[0])
            np.testing.assert_array_equal(f, ref[1])
    assert np.max(np.abs(np.linalg.norm(ref[0]-8, axis=1)-np.sqrt(36.5))) < .1

def test_strides_and_extreme():
    """检查非连续数组和极端数值。
    """
    a = np.arange(60, dtype=np.float64).reshape(3,4,5)[:,::-1,:]
    for v, f in [mc.marching_cubes(a, 24.5)]:
        ref = mc.marching_cubes(np.ascontiguousarray(a),24.5)
        np.testing.assert_array_equal(v,ref[0])
        np.testing.assert_array_equal(f,ref[1])
    a = np.empty((2,2,2))
    a[0] = -np.finfo(float).max
    a[1] = np.finfo(float).max
    v,f=mc.marching_cubes(a, 0)
    assert np.allclose(v[:,0],.5)
    assert np.isfinite(v).all()

@pytest.mark.parametrize("a", [np.zeros((2,2)), np.zeros((0,2,2)), np.full((2,2,2),np.nan),
                           np.full((2,2,2),np.inf), np.ones((2,2,2),complex)])
def test_invalid(a):
    """验证非法数据被明确拒绝。

    Args:
        a: 非法等值面输入样例。
    """
    with pytest.raises((ValueError, TypeError)):
        mc.marching_cubes(a)

def test_native_bad_inputs_subprocess():
    """在独立进程检查原生异常边界。
    """
    subprocess.run([sys.executable,"-c", """
import numpy as np
from sindre_bind.geometry._pymcubes import marching_cubes
for x in (np.empty((0,3,3)), np.empty((2,2)), np.full((2,2,2),np.nan)):
    try: marching_cubes(x, 0.)
    except ValueError: pass
    else: raise AssertionError("accepted invalid data")
"""],check=True,timeout=30)

def test_all_cube_cases():
    """覆盖全部 256 种体素角点配置。
    """
    for case in range(256):
        a=np.array([(case>>i)&1 for i in range(8)],np.float32).reshape(2,2,2)
        v,f=mc.marching_cubes(a,.5)
        assert np.isfinite(v).all()
        assert ((v>=0)&(v<=1)).all()
        assert f.size==0 or (f.min()>=0 and f.max()<len(v))

def test_unaligned_numpy():
    """检查未对齐 NumPy 输入的安全转换。
    """
    a=np.ndarray((2,2,2),dtype=np.float64,buffer=bytearray(65),offset=1)
    a[0]=-1; a[1]=1
    v,f=mc.marching_cubes(a,0)
    assert np.allclose(v[:,0],.5) and len(f)==2

def test_double_isovalue_precision():
    """验证原生 double 等值面阈值精度。
    """
    a=np.zeros((2,2,2),dtype=np.float32)
    a[1]=1
    level=0.15
    rounded=float(np.float32(level))
    assert level != rounded
    v,f=mc.marching_cubes(a,level)
    v32,f32=mc.marching_cubes(a,rounded)
    np.testing.assert_array_equal(f,f32)
    np.testing.assert_allclose(v[:,0],level,rtol=0,atol=1e-15)
    np.testing.assert_allclose(v32[:,0],rounded,rtol=0,atol=1e-15)
    assert np.max(np.abs(v[:,0]-v32[:,0]))>1e-9

def test_smoothing_gaussian_and_distance():
    """验证高斯平滑、距离场及网格提取。
    """
    scipy=pytest.importorskip("scipy")
    from scipy.ndimage import gaussian_filter
    a=np.zeros((12,13,14),bool); a[3:9,3:10,3:11]=True
    d,border,band=mc.signed_distance_function(a,2)
    assert (d[a]>0).all() and (d[~a]<0).all()
    assert np.array_equal(border,np.abs(d)<1)
    assert np.array_equal(band,np.abs(d)<=2)
    np.testing.assert_allclose(mc.smooth_gaussian(a,1.2),gaussian_filter(a.astype(float)-.5,1.2),atol=1e-14)
    v,f=mc.marching_cubes(mc.smooth(a,method="gaussian",sigma=1.2))
    assert len(v)>0 and len(f)>0

@pytest.mark.parametrize("shape",[(13,15),(11,13,15)])
def test_constrained_preserves_sign(shape):
    """验证约束平滑保持内外符号。

    Args:
        shape: 二维或三维测试形状。
    """
    pytest.importorskip("scipy")
    a=np.zeros(shape,bool); a[tuple(slice(3,-3) for _ in shape)]=True
    d=mc.smooth_constrained(a,max_iters=30)
    assert np.isfinite(d).all()
    assert (d[a]>=0).all() and (d[~a]<=0).all()
    assert np.any(d[a]>0) and np.any(d[~a]<0)

@pytest.mark.parametrize("value",[0,1])
def test_smoothing_constant(value):
    """确认常量场不会产生虚假表面。

    Args:
        value: 常量场取值。
    """
    pytest.importorskip("scipy")
    a=np.full((4,4,4),value)
    d,border,band=mc.signed_distance_function(a)
    assert not border.any() and not band.any()
    np.testing.assert_array_equal(mc.smooth_constrained(a),np.full(a.shape,value-.5))
    assert not len(mc.marching_cubes(d)[1])

def test_smoothing_invalid_budget_and_input():
    """检查平滑资源预算及非法参数。
    """
    pytest.importorskip("scipy")
    a=np.zeros((5,5,5)); a[2]=1
    with pytest.raises(ValueError): mc.smooth_constrained(a,max_band_voxels=1)
    with pytest.raises(ValueError): mc.smooth_gaussian(a,-1)
    with pytest.raises(ValueError): mc.smooth(a+.1)
    with pytest.raises(ValueError): mc.smooth_constrained(a,max_iters=-1)
