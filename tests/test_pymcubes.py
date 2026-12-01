import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pytest
from sindre_bind import pymcubes as mc

def test_plane_and_spacing():
    x = np.broadcast_to(np.arange(4, dtype=np.float32)[:, None, None], (4, 5, 6))
    v, f = mc.marching_cubes(x, 1.5, spacing=(2, 3, 4), origin=(10, 0, 0))
    assert v.shape == (30, 3)
    assert f.shape == (40, 3)
    assert np.allclose(v[:, 0], 13)
    assert f.min() >= 0 and f.max() < len(v)
    assert np.allclose(v[:, 1].min(), 0) and np.allclose(v[:, 2].max(), 20)

def test_empty_surface():
    v, f = mc.marching_cubes(np.zeros((3, 3, 3)), 1)
    assert v.shape == f.shape == (0, 3)

def test_sphere_and_concurrency():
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
    with pytest.raises((ValueError, TypeError)):
        mc.marching_cubes(a)

def test_native_bad_inputs_subprocess():
    subprocess.run([sys.executable,"-c", """
import numpy as np
from sindre_bind._pymcubes import marching_cubes
for x in (np.empty((0,3,3)), np.empty((2,2)), np.full((2,2,2),np.nan)):
    try: marching_cubes(x, 0.)
    except ValueError: pass
    else: raise AssertionError("accepted invalid data")
"""],check=True,timeout=30)

def test_all_cube_cases():
    for case in range(256):
        a=np.array([(case>>i)&1 for i in range(8)],np.float32).reshape(2,2,2)
        v,f=mc.marching_cubes(a,.5)
        assert np.isfinite(v).all()
        assert ((v>=0)&(v<=1)).all()
        assert f.size==0 or (f.min()>=0 and f.max()<len(v))

def test_unaligned_numpy():
    a=np.ndarray((2,2,2),dtype=np.float64,buffer=bytearray(65),offset=1)
    a[0]=-1; a[1]=1
    v,f=mc.marching_cubes(a,0)
    assert np.allclose(v[:,0],.5) and len(f)==2
