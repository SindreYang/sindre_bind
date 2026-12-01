import numpy as np
import pytest
from sindre_bind import rasterizer as r

V=np.array([[-1,-1,0,1],[1,-1,0,1],[-1,1,0,1]],np.float64)
F=np.array([[0,1,2]],np.int64)

def test_triangle():
    result=r.rasterize(V,F,5,5)
    assert result.face_id[0,0]==0
    assert result.face_id[4,4]==-1
    assert np.isclose(result.depth[0,0],.5)
    assert np.isinf(result.depth[4,4])
    np.testing.assert_allclose(result.barycentric[1,1],[.5,.25,.25])
    np.testing.assert_allclose(result.barycentric[result.mask].sum(1),1,atol=1e-6)
    assert np.isclose(r.interpolate(result,F,[0,4,8])[1,1],3)

def test_depth_and_ties():
    v=np.vstack([V,V,V])
    v[:3,2]=.5; v[3:6,2]=-.5; v[6:,2]=-.5
    f=np.arange(9).reshape(3,3)
    result=r.rasterize(v,f,10,10)
    assert np.all(result.face_id[result.mask]==1)
    assert np.allclose(result.depth[result.mask],.25)

def test_perspective():
    v=V.copy(); v[1]*=2
    result=r.rasterize(v,F,5,5)
    np.testing.assert_allclose(result.barycentric[1,1],np.array([.5,.125,.25])/.875,rtol=1e-6)

def test_degenerate_and_offscreen():
    v=V.copy(); v[:,:2]+=10
    assert not r.rasterize(v,F,20,20).mask.any()
    assert not r.rasterize(V,[[0,0,0]],20,20).mask.any()
    assert not r.rasterize(V,np.empty((0,3),int),20,20).mask.any()

def test_parallel_deterministic():
    # Distinct duplicate faces force the parallel path and exercise depth ties.
    f=np.repeat(F,150,axis=0)
    a=r.rasterize(V,f,256,256,threads=1)
    b=r.rasterize(V,f,256,256,threads=4)
    np.testing.assert_array_equal(a.face_id,b.face_id)
    np.testing.assert_array_equal(a.barycentric,b.barycentric)
    np.testing.assert_array_equal(a.depth,b.depth)

def test_invalid():
    for f in ([[0,-1,2]],[[0,1,3]]):
        with pytest.raises(ValueError): r.rasterize(V,f,20,20)
    v=V.copy(); v[0,3]=0
    with pytest.raises(ValueError): r.rasterize(v,F,20,20)
    with pytest.raises(ValueError): r.rasterize(V,F,100,100,max_pixels=5)
    v=V.copy(); v[0,0]=np.nan
    with pytest.raises(ValueError): r.rasterize(v,F,20,20)
