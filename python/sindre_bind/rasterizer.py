"""纯 CPU 光栅化、连续属性渲染、反投影和 UV 烘焙，无需图形上下文。"""
from dataclasses import dataclass
import numpy as np
from . import _rasterizer

def _faces(faces):
    """验证三角面数组并转换为连续 int64。

    Args:
        faces: 三角面索引 (M,3)。
    """
    f=np.asarray(faces)
    if f.dtype.kind not in "iu" or f.ndim!=2 or f.shape[1]!=3:
        raise ValueError("faces must be an integer (M,3) array")
    return np.require(f,dtype=np.int64,requirements=["C","A"])

@dataclass(frozen=True)
class RasterResult:
    """光栅化结果。

    Attributes:
        face_id: int32 面索引图，背景为 -1。
        barycentric: 原始三角面透视校正重心坐标 (H,W,3)。
        depth: float64 归一化深度，背景为 inf。
    """
    face_id: np.ndarray
    barycentric: np.ndarray
    depth: np.ndarray

    @property
    def mask(self):
        """返回有效像素的布尔掩码。"""
        return self.face_id>=0

def rasterize(clip_vertices,faces,width,height,*,threads=0,max_pixels=16777216):
    """将齐次裁剪坐标中的网格光栅化；保留原始面索引。

    Args:
        clip_vertices: 齐次坐标 (N,4)，支持跨相机平面裁剪。
        faces: 三角面索引 (M,3)。
        width: 图像宽度。
        height: 图像高度。
        threads: 线程数，0 自动选择。
        max_pixels: 像素数量上限。

    Returns:
        RasterResult；第 0 行对应 NDC y=-1，深度范围 [0,1]。
    """
    v=np.asarray(clip_vertices)
    if v.dtype.kind not in "fiu":
        raise TypeError("clip_vertices must be real numeric")
    return RasterResult(*_rasterizer.rasterize(np.require(v,dtype=np.float64,requirements=["C","A"]),_faces(faces),width,height,threads,max_pixels))

def get_visible_faces(result):
    """返回覆盖至少一个有效像素的面索引。

    Args:
        result: 光栅化结果。
    """
    return np.unique(result.face_id[result.mask])

def get_visible_vertices(result,faces):
    """获取可见三角面关联的顶点。

    Args:
        result: 光栅化结果。
        faces: 原始三角面索引。

    Returns:
        去重后的顶点索引；不等价于逐顶点遮挡检测。
    """
    return np.unique(_faces(faces)[get_visible_faces(result)])

def interpolate(result,faces,attributes,*,background=0,max_output_bytes=1073741824):
    """使用透视校正重心坐标插值连续顶点属性。

    Args:
        result: 光栅化结果。
        faces: 原始三角面索引。
        attributes: 顶点标量或多通道属性。
        background: 背景填充值。
        max_output_bytes: 输出字节上限。

    Returns:
        连续属性图像。
    """
    f=_faces(faces)
    a=np.asarray(attributes)
    scalar=a.ndim==1
    if scalar: a=a[:,None]
    if a.ndim!=2 or a.shape[1]<=0 or a.dtype.kind not in "fiub":
        raise ValueError("attributes must be real (N,) or (N,C)")
    if f.size and (f.min()<0 or f.max()>=len(a)):
        raise ValueError("face index out of range")
    ids=np.asarray(result.face_id)
    bary=np.asarray(result.barycentric)
    if ids.ndim!=2 or ids.dtype.kind not in "iu" or bary.shape!=ids.shape+(3,):
        raise ValueError("invalid raster result")
    if ids.size and (ids.min() < -1 or ids.max()>=len(f)):
        raise ValueError("raster face ID out of range")
    channels=a.shape[1]
    dtype=np.result_type(a.dtype,np.float32)
    if ids.size*channels*dtype.itemsize>max_output_bytes:
        raise ValueError("interpolated output exceeds byte budget")
    out=np.full((ids.size,channels),background,dtype=dtype)
    ids=ids.ravel()
    weights=bary.reshape(-1,3)
    chunk=max(1,min(65536, 4194304//(3*channels*dtype.itemsize)))
    for start in range(0,ids.size,chunk):
        end=min(start+chunk,ids.size)
        take=np.flatnonzero(ids[start:end]>=0)+start
        if take.size:
            out[take]=np.einsum("pi,pic->pc",weights[take],a[f[ids[take]]],optimize=False)
    out=out.reshape(result.face_id.shape+(channels,))
    return out[...,0] if scalar else out

def render_depth(result):
    """返回归一化深度图，背景为 inf。

    Args:
        result: 光栅化结果。
    """
    return result.depth
def render_mask(result):
    """返回有效像素掩码。

    Args:
        result: 光栅化结果。
    """
    return result.mask
def render_face_id(result):
    """返回原始三角面索引图。

    Args:
        result: 光栅化结果。
    """
    return result.face_id
render_attributes=interpolate
render_position=interpolate
render_vertex_color=interpolate

def render_normal(result,faces,normals):
    """渲染连续顶点法线并归一化。

    Args:
        result: 光栅化结果。
        faces: 原始三角面索引。
        normals: 顶点法线 (N,3)。

    Returns:
        单位法线图，零向量和背景保持零。
    """
    normals=np.asarray(normals)
    if normals.ndim!=2 or normals.shape[1]!=3:
        raise ValueError("normals must have shape (N,3)")
    n=interpolate(result,faces,normals)
    norm=np.linalg.norm(n,axis=-1,keepdims=True)
    return np.divide(n,norm,out=np.zeros_like(n),where=norm>0)

def render_labels(result,faces,labels,*,background=-1):
    """选择重心权重最大的顶点标签，不插值离散整数。

    Args:
        result: 光栅化结果。
        faces: 原始三角面索引。
        labels: 一维整数顶点标签。
        background: 背景整数标签。

    Returns:
        int64 标签图。
    """
    f=_faces(faces)
    labels=np.asarray(labels)
    if labels.ndim!=1 or labels.dtype.kind not in "iub":
        raise ValueError("labels must be a one-dimensional integer array")
    if f.size and (f.min()<0 or f.max()>=len(labels)):
        raise ValueError("face index out of range")
    mask=result.mask
    if labels.dtype.kind=="u" and labels.size and int(labels.max())>np.iinfo(np.int64).max:
        raise ValueError("labels exceed signed int64 range")
    if not isinstance(background,(int,np.integer)):
        raise ValueError("label background must be an integer")
    out=np.full(result.face_id.shape,background,dtype=np.int64)
    fi=result.face_id[mask]
    if fi.size and fi.max()>=len(f):
        raise ValueError("raster face ID out of range")
    corner=np.argmax(result.barycentric[mask],axis=1)
    out[mask]=labels[f[fi,corner]]
    return out

def render_texture(result,uv_faces,uv,texture,*,background=0):
    """按透视校正 UV 双线性采样纹理，v=0 对应底部。

    Args:
        result: 光栅化结果。
        uv_faces: UV 三角面索引。
        uv: 独立 UV 坐标 (T,2)。
        texture: 纹理数组 (H,W,C)。
        background: 背景填充值。

    Returns:
        连续纹理采样图。
    """
    uv=np.asarray(uv)
    texture=np.asarray(texture)
    if uv.ndim!=2 or uv.shape[1]!=2 or not np.isfinite(uv).all() or np.any((uv<0)|(uv>1)):
        raise ValueError("UV must be finite (N,2) in [0,1]")
    if texture.ndim!=3 or min(texture.shape)<=0 or texture.dtype.kind not in "fiu":
        raise ValueError("texture must be nonempty real (H,W,C)")
    coords=interpolate(result,uv_faces,uv)
    h,w,c=texture.shape
    dtype=np.result_type(texture.dtype,np.float32)
    if result.face_id.size*c*dtype.itemsize>1073741824:
        raise ValueError("texture output exceeds byte budget")
    out=np.full(result.face_id.shape+(c,),background,dtype=dtype)
    flat=out.reshape(-1,c); xy=coords.reshape(-1,2); mask=result.mask.ravel()
    chunk=max(1,min(65536,4194304//(4*c*dtype.itemsize)))
    for start in range(0,len(flat),chunk):
        take=np.flatnonzero(mask[start:start+chunk])+start
        if not take.size: continue
        x=np.clip(xy[take,0],0,1)*(w-1); y=(1-np.clip(xy[take,1],0,1))*(h-1)
        x0=np.floor(x).astype(np.intp); y0=np.floor(y).astype(np.intp)
        x1=np.minimum(x0+1,w-1); y1=np.minimum(y0+1,h-1)
        dx=(x-x0)[:,None]; dy=(y-y0)[:,None]
        flat[take]=(1-dy)*((1-dx)*texture[y0,x0]+dx*texture[y0,x1])+dy*((1-dx)*texture[y1,x0]+dx*texture[y1,x1])
    return out

def _accumulate_view(result, faces, image, vertex_count, confidence, max_output_bytes, threads):
    """验证输入并调用原生连续属性累积器。

    Args:
        result: 光栅化结果。
        faces: 原始三角面。
        image: 二维特征图。
        vertex_count: 原始顶点数。
        confidence: 像素权重或 None。
        max_output_bytes: 累积数组字节预算。
        threads: 反投影线程数，0 为默认串行策略。
    """
    ids=np.asarray(result.face_id)
    bary=np.asarray(result.barycentric)
    image=np.asarray(image)
    if ids.ndim!=2 or ids.dtype.kind not in "iu":
        raise ValueError("face_id must be a 2D integer array")
    if ids.size and (int(ids.min())<-1 or int(ids.max())>np.iinfo(np.int32).max):
        raise ValueError("raster face index out of range")
    if bary.dtype.kind not in "fiu" or image.dtype.kind not in "fiu":
        raise TypeError("barycentric and image must be real numeric")
    scalar=image.ndim==2
    if scalar:
        image=image[...,None]
    if confidence is None:
        confidence=np.ones(ids.shape,dtype=np.float32)
    else:
        confidence=np.asarray(confidence)
        if confidence.dtype.kind not in "fiub":
            raise TypeError("confidence must be real numeric")
    if not isinstance(vertex_count,(int,np.integer)) or vertex_count<0:
        raise ValueError("vertex_count must be a nonnegative integer")
    if not isinstance(max_output_bytes,(int,np.integer)) or max_output_bytes<=0:
        raise ValueError("max_output_bytes must be positive")
    if not isinstance(threads,(int,np.integer)) or not 0<=threads<=32:
        raise ValueError("threads must be in [0,32]")
    a,w=_rasterizer.accumulate_pixels(
        np.require(ids,dtype=np.int32,requirements=["C","A"]),
        np.require(bary,dtype=np.float32,requirements=["C","A"]),
        faces,np.require(image,dtype=np.float32,requirements=["C","A"]),
        np.require(confidence,dtype=np.float32,requirements=["C","A"]),
        int(vertex_count),int(max_output_bytes),int(threads))
    return a,w,scalar

def _normalize_projection(sums, weights, scalar):
    """归一化有观测顶点，未观测顶点保持零。

    Args:
        sums: 未归一化顶点属性。
        weights: 顶点累积权重。
        scalar: 是否为标量属性。
    """
    # Divide in place without allocating a second (N,C) array.
    np.divide(sums,weights[:,None],out=sums,where=weights[:,None]>0)
    return (sums[:,0] if scalar else sums),weights

def project_to_mesh(result, faces, image, vertex_count, *, confidence=None,
                    max_output_bytes=1073741824, threads=0):
    """将二维连续属性反投影到原始网格顶点。

    Args:
        result: rasterize 返回的面索引与重心坐标。
        faces: 原始三角面索引，形状 (M,3)。
        image: 标量图 (H,W) 或连续特征图 (H,W,C)。
        vertex_count: 原始顶点数，包含未被观测的顶点。
        confidence: 可选非负像素权重 (H,W)，零表示忽略。
        max_output_bytes: 单视图顶点累积数组的最大字节数。
        threads: 0 或 1 使用串行；显式多线程按通道分片，低维仍采用串行。

    Returns:
        (attributes, weights)，连续属性为 float64；权重为零表示未观测。

    Raises:
        ValueError: 形状、索引、权重或资源预算非法。

    Note:
        不对离散标签插值。调用期间不得修改输入缓冲区。
    """
    a,w,scalar=_accumulate_view(result,_faces(faces),image,vertex_count,
                               confidence,max_output_bytes,threads)
    return _normalize_projection(a,w,scalar)

def fuse_multiview(views, faces, vertex_count, *, max_output_bytes=1073741824, threads=0):
    """按像素置信度和重心权重融合多个视图，逐视图处理。

    Args:
        views: 可迭代的 (result,image,confidence) 三元组；confidence 可为 None。
        faces: 与全部视图一致的原始三角面索引。
        vertex_count: 原始顶点数。
        max_output_bytes: 每组顶点累积数组的最大字节数。
        threads: 每视图反投影线程数，0 为默认串行策略。

    Returns:
        (attributes, weights)，权重为零的顶点保持零。融合时最多同时
        保留两组顶点累积数组，不要求所有图像常驻内存。

    Raises:
        ValueError: 视图为空、通道不一致或输入非法。
    """
    f=_faces(faces)
    total=None
    weights=None
    scalar=None
    for result,image,confidence in views:
        a,w,is_scalar=_accumulate_view(result,f,image,vertex_count,confidence,max_output_bytes,threads)
        if total is None:
            total,weights,scalar=a,w,is_scalar
        else:
            if a.shape!=total.shape or is_scalar!=scalar:
                raise ValueError("all views must have the same attribute shape")
            total+=a
            weights+=w
            del a,w
    if total is None:
        raise ValueError("at least one view is required")
    return _normalize_projection(total,weights,scalar)

def render_multiview(vertices,faces,matrices,width,height,*,threads=0,max_pixels=16777216):
    """依次生成不同相机的光栅化结果，不缓存所有视图。

    Args:
        vertices: 三维顶点 (N,3)。
        faces: 原始三角面索引 (M,3)。
        matrices: 可迭代的 (4,4) 模型视图投影矩阵，采用列向量约定。
        width: 图像宽度。
        height: 图像高度。
        threads: CPU 线程数，0 为自动选择。
        max_pixels: 每张图像的像素预算。

    Yields:
        RasterResult: 对应相机的可见面、重心坐标及深度。
    """
    v=np.asarray(vertices)
    if v.ndim!=2 or v.shape[1]!=3 or v.dtype.kind not in "fiu":
        raise ValueError("vertices must be real (N,3)")
    v=np.asarray(v,dtype=np.float64)
    if not np.isfinite(v).all():
        raise ValueError("vertices must be finite")
    homogeneous=np.ones((len(v),4),dtype=np.float64)
    homogeneous[:,:3]=v
    f=_faces(faces)
    for matrix in matrices:
        m=np.asarray(matrix)
        if m.shape!=(4,4) or m.dtype.kind not in "fiu" or not np.isfinite(m).all():
            raise ValueError("each camera matrix must be finite real (4,4)")
        yield rasterize(homogeneous@m.T,f,width,height,threads=threads,max_pixels=max_pixels)

def bake_attributes(uv, uv_faces, faces, attributes, width, height, *,
                    background=0, threads=0, max_pixels=16777216,
                    max_output_bytes=1073741824):
    """将网格顶点连续属性烘焙到 UV 图像。

    Args:
        uv: 独立 UV 坐标 (T,2)，范围 [0,1]。
        uv_faces: 每个三角面的 UV 索引 (M,3)。
        faces: 对应的原始几何三角面索引 (M,3)。
        attributes: 顶点标量或连续多通道属性。
        width: 图像宽度。
        height: 图像高度。
        background: 未覆盖像素值。
        threads: 光栅化线程数，0 为自动。
        max_pixels: 图像像素预算。
        max_output_bytes: 烘焙输出字节预算。

    Returns:
        (image, mask)，图像第 0 行对应 UV v=1。
        重叠 UV 岛由较小的原始面索引确定；未覆盖处不自动补洞。
    """
    uv=np.asarray(uv)
    if uv.ndim!=2 or uv.shape[1]!=2 or uv.dtype.kind not in "fiu":
        raise ValueError("uv must be real (T,2)")
    if not np.isfinite(uv).all() or ((uv<0)|(uv>1)).any():
        raise ValueError("uv must be finite and in [0,1]")
    f=_faces(faces)
    uf=_faces(uv_faces)
    if uf.shape!=f.shape:
        raise ValueError("uv_faces and faces must have identical shapes")
    clip=np.ones((len(uv),4),dtype=np.float64)
    clip[:,0]=2*uv[:,0].astype(np.float64)-1
    clip[:,1]=1-2*uv[:,1].astype(np.float64)
    clip[:,2]=0
    result=rasterize(clip,uf,width,height,threads=threads,max_pixels=max_pixels)
    image=interpolate(result,f,attributes,background=background,
                      max_output_bytes=max_output_bytes)
    return image,result.mask


def bake_texture(uv, uv_faces, faces, colors, width, height, **kwargs):
    """烘焙顶点颜色，返回纹理图和覆盖掩码。

    Args:
        uv: UV 坐标 (T,2)。
        uv_faces: UV 三角面索引。
        faces: 几何三角面索引。
        colors: 顶点 RGB、RGBA 或其他连续颜色通道。
        width: 纹理宽度。
        height: 纹理高度。
        **kwargs: 传递给 bake_attributes 的可选参数。

    Returns:
        纹理图与覆盖掩码。
    """
    return bake_attributes(uv,uv_faces,faces,colors,width,height,**kwargs)


def rasterize_batch(clip_vertices, faces, width, height, *, threads=0,
                    max_pixels=16777216):
    """逐个处理一批同拓扑齐次坐标网格，不缓存全部输出。

    Args:
        clip_vertices: (B,N,4) 数组或逐网格可迭代对象。
        faces: 共用原始三角面索引。
        width: 图像宽度。
        height: 图像高度。
        threads: CPU 线程数。
        max_pixels: 单张图像像素预算。

    Yields:
        RasterResult: 每组坐标的光栅化结果。
    """
    f=_faces(faces)
    for v in clip_vertices:
        yield rasterize(v,f,width,height,threads=threads,max_pixels=max_pixels)
