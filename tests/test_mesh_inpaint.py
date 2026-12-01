import numpy as np
import pytest
from sindre_bind import mesh_inpaint as mi

V=np.array([[0,0,0],[1,0,0],[0,1,0],[4,4,4]],np.float32)
F=np.array([[0,1,2]],np.int64)
UV=np.array([[0,0],[1,0],[0,1]],np.float32)

@pytest.mark.parametrize("method",["forward","smooth"])
def test_propagation(method):
    a=np.array([[2,3],[99,99],[99,99],[99,99]],np.float32)
    b,m=mi.inpaint_vertex_attributes(V,F,a,[1,0,0,0],method=method)
    np.testing.assert_allclose(b[:3],np.tile(a[0],(3,1)))
    np.testing.assert_array_equal(m,[1,2,2,0])
    np.testing.assert_array_equal(b[3],[0,0])
    assert a[1,0]==99

def test_winding_and_duplicates():
    a=np.array([0.,4.,999.,999.])
    x,m=mi.inpaint_vertex_attributes(V,F,a,[1,1,0,0])
    y,n=mi.inpaint_vertex_attributes(V,np.vstack([F,F[:,::-1],F]),a,[1,1,0,0])
    np.testing.assert_array_equal(x,y)
    np.testing.assert_array_equal(m,n)
    assert np.isclose(x[2],4/3)

@pytest.mark.parametrize("channels",[1,3,4,16])
def test_texture(channels):
    t=np.zeros((2,2,channels),np.float32)
    t[1,0]=7
    mask=np.array([[0,0],[255,0]],np.uint8)
    out,m=mi.inpaint_texture(t,mask,V,UV,F,F)
    assert out.shape==t.shape
    assert np.all(out[1,0]==7) and np.all(out[1,1]==7)
    assert m[0,1]==0 and m[1,1]==255
    assert np.all(t[1,1]==0)
    colors,flags=mi.inpaint_vertex_colors(t,mask,V,UV,F,F)
    assert np.all(colors[:3]==7) and flags[3]==0

@pytest.mark.parametrize("bad",[np.array([[0,1,4]]),np.array([[0,-1,2]]),np.array([[0,1,2.5]])])
def test_invalid_indices(bad):
    with pytest.raises((ValueError,TypeError)):
        mi.inpaint_vertex_attributes(V,bad,np.ones(4),[1,0,0,0])

def test_invalid_uv():
    uv=UV.copy(); uv[0,0]=2
    with pytest.raises(ValueError):
        mi.inpaint_texture(np.zeros((2,2,3)),np.ones((2,2)),V,uv,F,F)

def test_native_malformed_subprocess():
    import subprocess,sys
    subprocess.run([sys.executable,"-c", """
import numpy as np
from sindre_bind import _mesh_inpaint as m
v=np.zeros((3,3),np.float32)
a=np.zeros((3,4),np.float32)
mask=np.ones(3,np.uint8)
for f in (np.array([[0,1,3]],np.int64),np.array([[0,-1,2]],np.int64),np.array([0,1,2],np.int64)):
    try: m.inpaint(v,f,a,mask,0)
    except ValueError: pass
    else: raise AssertionError("invalid faces accepted")
"""],check=True,timeout=30)

def test_known_color_and_seams():
    t=np.zeros((2,2,4),np.float32); t[1,0]=1; t[0,0]=3
    m=np.array([[255,0],[255,0]],np.uint8)
    f=np.array([[0,1,2],[0,2,1]],np.int64)
    uv_faces=np.array([[0,1,2],[2,0,1]],np.int64)
    out,flags=mi.inpaint_texture(t,m,V,UV,f,uv_faces)
    np.testing.assert_array_equal(out[m>0],t[m>0])
    assert np.all(flags[m>0]==255)
