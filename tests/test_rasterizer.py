"""CPU 几何模块功能与异常边界回归测试。"""
import numpy as np
import pytest
from sindre_bind.geometry import rasterizer as r

V=np.array([[-1,-1,0,1],[1,-1,0,1],[-1,1,0,1]],np.float64)
F=np.array([[0,1,2]],np.int64)

def test_triangle():
    """检查三角面覆盖和重心坐标。
    """
    result=r.rasterize(V,F,5,5)
    assert result.face_id[0,0]==0
    assert result.face_id[4,4]==-1
    assert np.isclose(result.depth[0,0],.5)
    assert np.isinf(result.depth[4,4])
    np.testing.assert_allclose(result.barycentric[1,1],[.5,.25,.25])
    np.testing.assert_allclose(result.barycentric[result.mask].sum(1),1,atol=1e-6)
    assert np.isclose(r.interpolate(result,F,[0,4,8])[1,1],3)

def test_depth_and_ties():
    """检查深度遮挡及平局规则。
    """
    v=np.vstack([V,V,V])
    v[:3,2]=.5; v[3:6,2]=-.5; v[6:,2]=-.5
    f=np.arange(9).reshape(3,3)
    result=r.rasterize(v,f,10,10)
    assert np.all(result.face_id[result.mask]==1)
    assert np.allclose(result.depth[result.mask],.25)

def test_perspective():
    """验证透视校正插值。
    """
    v=V.copy(); v[1]*=2
    result=r.rasterize(v,F,5,5)
    np.testing.assert_allclose(result.barycentric[1,1],np.array([.5,.125,.25])/.875,rtol=1e-6)

def test_degenerate_and_offscreen():
    """验证退化面和屏幕外三角面。
    """
    v=V.copy(); v[:,:2]+=10
    assert not r.rasterize(v,F,20,20).mask.any()
    assert not r.rasterize(V,[[0,0,0]],20,20).mask.any()
    assert not r.rasterize(V,np.empty((0,3),int),20,20).mask.any()

def test_parallel_deterministic():
    """比较不同线程数的确定性输出。
    """
    # Distinct duplicate faces force the parallel path and exercise depth ties.
    f=np.repeat(F,150,axis=0)
    a=r.rasterize(V,f,256,256,threads=1)
    b=r.rasterize(V,f,256,256,threads=4)
    np.testing.assert_array_equal(a.face_id,b.face_id)
    np.testing.assert_array_equal(a.barycentric,b.barycentric)
    np.testing.assert_array_equal(a.depth,b.depth)

def test_invalid():
    """验证非法数据被明确拒绝。
    """
    for f in ([[0,-1,2]],[[0,1,3]]):
        with pytest.raises(ValueError): r.rasterize(V,f,20,20)
    with pytest.raises(ValueError): r.rasterize(V,F,100,100,max_pixels=5)
    v=V.copy(); v[0,0]=np.nan
    with pytest.raises(ValueError): r.rasterize(v,F,20,20)

def test_reference_random_triangle():
    """对照随机三角面的解析重心坐标。
    """
    rng=np.random.default_rng(4)
    for _ in range(20):
        v=np.column_stack((rng.uniform(-1,1,(3,2)),np.zeros(3),np.ones(3)))
        m=np.vstack((v[:,:2].T,np.ones(3)))
        if abs(np.linalg.det(m))<1e-5: continue
        r0=r.rasterize(v,F,17,13)
        for y in range(13):
            for x in range(17):
                ref=np.linalg.solve(m,[x/8-1,y/6-1,1])
                if ref.min()>1e-8:
                    assert r0.face_id[y,x]==0
                    np.testing.assert_allclose(r0.barycentric[y,x],ref,atol=1e-6)
                elif ref.min()<-1e-8:
                    assert r0.face_id[y,x]==-1

def test_labels_and_texture():
    """检查离散标签和纹理采样。
    """
    result=r.rasterize(V,F,5,5)
    labels=r.render_labels(result,F,[10,20,30])
    assert labels[0,0]==10 and labels[4,4]==-1
    uv=np.array([[0,0],[1,0],[0,1]],np.float32)
    tex=np.arange(12,dtype=np.float32).reshape(2,2,3)
    image=r.render_texture(result,F,uv,tex)
    np.testing.assert_allclose(image[0,0],tex[1,0])
    np.testing.assert_allclose(image[0,4],tex[1,1])

def test_native_malformed_subprocess():
    """在独立进程验证非法原生输入不导致崩溃。
    """
    import subprocess,sys
    subprocess.run([sys.executable,"-c", """
import numpy as np
from sindre_bind.geometry import _rasterizer as r
v=np.zeros((3,4)); v[:,3]=1
for f in (np.array([[0,1,3]],np.int64),np.array([[0,-1,2]],np.int64),np.array([0,1,2],np.int64)):
    try: r.rasterize(v,f,16,16,1,256)
    except ValueError: pass
    else: raise AssertionError("invalid faces accepted")
"""],check=True,timeout=30)

@pytest.mark.parametrize("behind_w",[-.5,0.0])
def test_camera_crossing_original_barycentrics(behind_w):
    """验证相机平面裁剪保留原始三角面重心映射。

    Args:
        behind_w: 相机平面后方顶点的齐次坐标 w。
    """
    v=np.array([[-.8,-.7,0,1],[.8,-.7,0,1],[0,.5,-1,behind_w]],float)
    out=r.rasterize(v,F,65,65)
    assert out.mask.sum()>30
    yy,xx=np.nonzero(out.mask)
    b=out.barycentric[out.mask].astype(float)
    np.testing.assert_allclose(b.sum(axis=1),1,atol=1e-6)
    assert (b>=0).all()
    p=b@v
    assert (p[:,3]>0).all()
    np.testing.assert_allclose(p[:,0]/p[:,3],xx/32-1,atol=2e-6)
    np.testing.assert_allclose(p[:,1]/p[:,3],yy/32-1,atol=2e-6)
    np.testing.assert_allclose(p[:,2]/p[:,3]*.5+.5,out.depth[out.mask],atol=2e-6)
    assert np.all(out.face_id[out.mask]==0)

def test_behind_camera():
    """验证相机背面三角面不产生像素。
    """
    v=V.copy(); v[:,3]=-1
    assert not r.rasterize(v,F,20,20).mask.any()

def test_project_to_mesh_constant_and_unobserved():
    """检查常量特征反投影与未观测顶点。
    """
    result=r.rasterize(V,F,31,19)
    image=np.full((19,31,4),[1,2,3,4],dtype=np.float32)
    image[~result.mask]=np.nan
    a,w=r.project_to_mesh(result,F,image,4)
    np.testing.assert_allclose(a[:3],np.tile([1,2,3,4],(3,1)),atol=1e-12)
    assert (w[:3]>0).all()
    assert w[3]==0 and (a[3]==0).all()
    assert np.isclose(w.sum(),result.mask.sum())

def test_project_to_mesh_reference():
    """对照反投影权重与属性累积。
    """
    rng=np.random.default_rng(18)
    result=r.rasterize(V,F,17,21)
    image=rng.random((21,17,7),dtype=np.float32)
    conf=rng.random((21,17),dtype=np.float32)
    a,w=r.project_to_mesh(result,F,image,3,confidence=conf)
    b=result.barycentric[result.mask].astype(float)
    b/=b.sum(axis=1,keepdims=True)
    weights=b*conf[result.mask,None]
    expected_w=weights.sum(axis=0)
    expected_a=(weights.T@image[result.mask].astype(float))/expected_w[:,None]
    np.testing.assert_allclose(w,expected_w,rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(a,expected_a,rtol=1e-12,atol=1e-12)

def test_fuse_multiview_streaming():
    """验证多视图逐次融合和加权结果。
    """
    result=r.rasterize(V,F,11,13)
    images=(np.full((13,11),v,dtype=np.float32) for v in (2,6))
    views=((result,im,np.full((13,11),c,dtype=np.float32))
           for im,c in zip(images,(1,3)))
    a,w=r.fuse_multiview(views,F,4)
    np.testing.assert_allclose(a[:3],5)
    assert a[3]==0 and w[3]==0
    assert np.isclose(w.sum(),4*result.mask.sum())

def test_project_invalid_inputs():
    """验证反投影非法输入检查。
    """
    result=r.rasterize(V,F,9,9)
    image=np.ones((9,9),np.float32)
    with pytest.raises(ValueError):
        r.project_to_mesh(result,F,image,2)
    with pytest.raises(ValueError):
        r.project_to_mesh(result,F,image,3,max_output_bytes=1)
    with pytest.raises(ValueError):
        r.project_to_mesh(result,F,image,3,confidence=-image)
    with pytest.raises(ValueError):
        r.project_to_mesh(result,F,image*np.nan,3)
    with pytest.raises(ValueError):
        r.fuse_multiview([],F,3)
    bad=r.RasterResult(np.full((9,9),10,np.int32),result.barycentric,result.depth)
    with pytest.raises(ValueError):
        r.project_to_mesh(bad,F,image,3)
    bad=r.RasterResult(result.face_id,np.full((9,9,3),np.nan,np.float32),result.depth)
    with pytest.raises(ValueError):
        r.project_to_mesh(bad,F,image,3)

def test_render_multiview():
    """验证逐相机生成光栅化结果。
    """
    m=np.eye(4); moved=m.copy(); moved[0,3]=5
    views=r.render_multiview(V[:,:3],F,iter([m,moved]),21,17)
    first=next(views); second=next(views)
    assert first.mask.any() and not second.mask.any()
    np.testing.assert_array_equal(first.face_id,r.rasterize(V,F,21,17).face_id)
    with pytest.raises(StopIteration):
        next(views)

def test_uv_bake_separate_indices():
    """验证独立 UV 索引烘焙。
    """
    uv=np.array([[0,0],[1,0],[0,1],[1,1]],float)
    f=np.array([[0,1,2],[1,3,2]],np.int64)
    uf=np.array([[2,3,0],[3,1,0]],np.int64)
    a=np.array([10,20,30,40],float)
    image,mask=r.bake_attributes(uv,uf,f,a,5,5)
    assert mask.all()
    np.testing.assert_allclose([image[0,0],image[0,4],image[4,0],image[4,4]],[10,20,30,40])
    colors=np.tile(a[:,None],(1,3))
    tex,m=r.bake_texture(uv,uf,f,colors,5,5)
    np.testing.assert_allclose(tex[...,0],image)
    np.testing.assert_array_equal(m,mask)

def test_bake_uncovered_and_overlap():
    """检查 UV 重叠及未覆盖区域。
    """
    uv=np.array([[0,0],[1,0],[0,1]],float)
    f=np.array([[0,1,2],[3,4,5]],np.int64)
    uf=np.repeat(F,2,axis=0)
    a=np.array([1,1,1,9,9,9])
    im,mask=r.bake_attributes(uv,uf,f,a,9,9,background=-2)
    assert np.all(im[mask]==1)
    assert np.all(im[~mask]==-2)
    assert not mask[0,8]
    with pytest.raises(ValueError): r.bake_attributes(uv,uf[:1],f,a,9,9)

def test_rasterize_batch():
    """验证逐批光栅化。
    """
    outside=V.copy();outside[:,0]+=5
    results=r.rasterize_batch(iter([V,outside]),F,11,13)
    assert next(results).mask.any()
    assert not next(results).mask.any()
    with pytest.raises(StopIteration): next(results)


@pytest.mark.parametrize("channels",[64,129,256])
def test_backproject_parallel_consistency(channels):
    """对照高维反投影串行与通道并行的输出、权重及非法输入处理。

    Args:
        channels: 输入特征通道数，覆盖非整除分片。
    """
    rng=np.random.default_rng(31)
    result=r.rasterize(V,F,65,65)
    image=rng.normal(size=(65,65,channels)).astype(np.float32)
    conf=rng.random((65,65),dtype=np.float32)
    conf[::3]=0
    image[~result.mask]=np.nan
    a,w=r.project_to_mesh(result,F,image,4,confidence=conf,threads=1)
    b,z=r.project_to_mesh(result,F,image,4,confidence=conf,threads=4)
    default,dw=r.project_to_mesh(result,F,image,4,confidence=conf)
    np.testing.assert_array_equal(default,a)
    np.testing.assert_array_equal(dw,w)
    np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-12)
    np.testing.assert_array_equal(w,z)
    assert not z[3] and not b[3].any()
    image[0,0]=np.nan
    conf[0,0]=1
    with pytest.raises(ValueError):
        r.project_to_mesh(result,F,image,4,confidence=conf,threads=4)
    with pytest.raises(ValueError):
        r.project_to_mesh(result,F,image,4,threads=33)
