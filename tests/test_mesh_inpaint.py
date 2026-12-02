"""CPU 几何模块功能与异常边界回归测试。"""
import numpy as np
import pytest
from sindre_bind.geometry import mesh_inpaint as mi

V=np.array([[0,0,0],[1,0,0],[0,1,0],[4,4,4]],np.float32)
F=np.array([[0,1,2]],np.int64)
UV=np.array([[0,0],[1,0],[0,1]],np.float32)

@pytest.mark.parametrize("method",["forward","smooth"])
def test_propagation(method):
    """检查已知属性固定、未知属性传播及孤立区域处理。

    Args:
        method: 属性传播模式。
    """
    a=np.array([[2,3],[99,99],[99,99],[99,99]],np.float32)
    b,m=mi.inpaint_vertex_attributes(V,F,a,[1,0,0,0],method=method)
    np.testing.assert_allclose(b[:3],np.tile(a[0],(3,1)))
    np.testing.assert_array_equal(m,[1,2,2,0])
    np.testing.assert_array_equal(b[3],[0,0])
    assert a[1,0]==99

def test_winding_and_duplicates():
    """检查反向和重复三角面不改变传播结果。
    """
    a=np.array([0.,4.,999.,999.])
    x,m=mi.inpaint_vertex_attributes(V,F,a,[1,1,0,0])
    y,n=mi.inpaint_vertex_attributes(V,np.vstack([F,F[:,::-1],F]),a,[1,1,0,0])
    np.testing.assert_array_equal(x,y)
    np.testing.assert_array_equal(m,n)
    assert np.isclose(x[2],4/3)

@pytest.mark.parametrize("channels",[1,3,4,16])
def test_texture(channels):
    """验证纹理采样与补全的结果及状态。

    Args:
        channels: 纹理通道数。
    """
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
    """确认非法三角面索引抛出异常。

    Args:
        bad: 非法索引测试样例。
    """
    with pytest.raises((ValueError,TypeError)):
        mi.inpaint_vertex_attributes(V,bad,np.ones(4),[1,0,0,0])

def test_invalid_uv():
    """确认越界 UV 坐标被拒绝。
    """
    uv=UV.copy(); uv[0,0]=2
    with pytest.raises(ValueError):
        mi.inpaint_texture(np.zeros((2,2,3)),np.ones((2,2)),V,uv,F,F)

def test_native_malformed_subprocess():
    """在独立进程验证非法原生输入不导致崩溃。
    """
    import subprocess,sys
    subprocess.run([sys.executable,"-c", """
import numpy as np
from sindre_bind.geometry import _mesh_inpaint as m
v=np.zeros((3,3),np.float32)
a=np.zeros((3,4),np.float32)
mask=np.ones(3,np.uint8)
for f in (np.array([[0,1,3]],np.int64),np.array([[0,-1,2]],np.int64),np.array([0,1,2],np.int64)):
    try: m.inpaint(v,f,a,mask,0)
    except ValueError: pass
    else: raise AssertionError("invalid faces accepted")
"""],check=True,timeout=30)

def test_known_color_and_seams():
    """检查已知颜色与 UV 接缝处理。
    """
    t=np.zeros((2,2,4),np.float32); t[1,0]=1; t[0,0]=3
    m=np.array([[255,0],[255,0]],np.uint8)
    f=np.array([[0,1,2],[0,2,1]],np.int64)
    uv_faces=np.array([[0,1,2],[2,0,1]],np.int64)
    out,flags=mi.inpaint_texture(t,m,V,UV,f,uv_faces)
    np.testing.assert_array_equal(out[m>0],t[m>0])
    assert np.all(flags[m>0]==255)

def test_labels_preserve_int64_and_ties():
    """检查大整数标签精度和确定性平局投票。
    """
    v=np.array([[-1,0,0],[1,0,0],[0,0,0],[5,5,5]],np.float32)
    labels=np.array([2**60+3,2**60+1,0,0],np.int64)
    out,status=mi.inpaint_labels(v,F,labels,[1,1,0,0])
    np.testing.assert_array_equal(out,[2**60+3,2**60+1,2**60+1,-1])
    np.testing.assert_array_equal(status,[1,1,2,0])

def test_face_attributes_shared_edge():
    """验证面属性仅经共享边传播。
    """
    v=np.array([[0,0,0],[1,0,0],[0,1,0],[1,1,0],[2,0,0],[2,1,0]],np.float32)
    f=np.array([[0,1,2],[1,3,2],[1,4,5]],np.int64)
    a,status=mi.inpaint_face_attributes(v,f,[3,9,8],[1,0,0])
    np.testing.assert_allclose(a,[3,3,0])
    np.testing.assert_array_equal(status,[1,2,0])
    labels,status=mi.inpaint_labels(v,f,[9,4,5],[1,0,0],domain="face")
    np.testing.assert_array_equal(labels,[9,9,-1])

def test_nonmanifold_face_adjacency():
    """验证非流形面邻接的传播行为。
    """
    v=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[0,-1,0]],np.float32)
    f=np.array([[0,1,2],[0,1,3],[0,1,4]],np.int64)
    a,status=mi.inpaint_face_attributes(v,f,[0,7,0],[0,1,0])
    np.testing.assert_allclose(a,7)
    np.testing.assert_array_equal(status,[2,1,2])

def test_probabilities_normalize():
    """验证概率补全与归一化。
    """
    p=np.array([[2,6],[np.nan,np.nan],[8,0],[0,0]],np.float32)
    out,status=mi.inpaint_probabilities(V,F,p,[1,0,1,0])
    np.testing.assert_allclose(out[[0,2]],[[.25,.75],[1,0]])
    np.testing.assert_allclose(out[:3].sum(axis=1),1,atol=1e-7)
    np.testing.assert_array_equal(out[3],[0,0])
    np.testing.assert_array_equal(status,[1,2,1,0])

def test_invalid_domains():
    """检查非法属性域、标签和概率输入。
    """
    with pytest.raises(ValueError): mi.inpaint_face_attributes(V,[[0,1,4]],[1],[1])
    with pytest.raises(ValueError): mi.inpaint_labels(V,F,[1.,2.,3.,4.],[1,0,0,0])
    with pytest.raises(ValueError): mi.inpaint_labels(V,F,[1,2,3,4],[1,0,0,0],domain="invalid")
    with pytest.raises(ValueError): mi.inpaint_probabilities(V,F,np.zeros((4,2)),[1,0,0,0])
