"""CPU 网格属性、离散标签、概率与 UV 顶点采样补全。"""
import numpy as np
from . import _mesh_inpaint as _native

def _indices(a):
    """验证索引类型并转为连续 int64。

    Args:
        a: 整数索引数组。
    """
    a=np.asarray(a)
    if a.dtype.kind not in "iu":
        raise TypeError("indices must be integers")
    return np.require(a,dtype=np.int64,requirements=["C","A"])

def _mask(a):
    """将有限数值掩码转换为 0/1。

    Args:
        a: 掩码数组。
    """
    a=np.asarray(a)
    if a.dtype.kind not in "biuf" or (a.dtype.kind=="f" and not np.isfinite(a).all()):
        raise ValueError("mask must be finite real numeric or boolean")
    return np.ascontiguousarray(a!=0,dtype=np.uint8)

def _texture_mask(a):
    """将已知像素掩码转换为 0/255。

    Args:
        a: 像素掩码。
    """
    return _mask(a)*np.uint8(255)

def _values(a):
    """将连续实数属性转换为 float32。

    Args:
        a: 属性数组。
    """
    a=np.asarray(a)
    if a.dtype.kind not in "fiub":
        raise TypeError("expected real numeric data")
    return np.require(a,dtype=np.float32,requirements=["C","A"])

def _iterations(method, iterations):
    """检查传播模式并确定迭代次数。

    Args:
        method: forward 或 smooth。
        iterations: 显式迭代次数或 None。
    """
    if method not in ("forward","smooth"):
        raise ValueError("method must be forward or smooth")
    if iterations is None:
        return 0 if method=="forward" else 2
    if not isinstance(iterations,(int,np.integer)) or not 0<=iterations<=1000:
        raise ValueError("iterations must be in [0,1000]")
    return int(iterations)

def inpaint_vertex_attributes(vertices,faces,attributes,known,*,method="forward",iterations=None):
    """沿网格边传播连续属性，固定原始已知属性。

    Args:
        vertices: 顶点坐标 (N,3)。
        faces: 三角面索引 (M,3)。
        attributes: 顶点标量或多通道属性。
        known: 已知顶点掩码。
        method: forward 或 smooth。
        iterations: 可选平滑次数。

    Returns:
        float32 属性及状态（0 未补全、1 已知、2 推断）。
    """
    a=_values(attributes)
    scalar=a.ndim==1
    if scalar: a=a[:,None]
    v,m=_native.inpaint(_values(vertices),_indices(faces),a,_mask(known),_iterations(method,iterations))
    return (v[:,0] if scalar else v),m

def inpaint_texture(texture,mask,vertices,uv,faces,uv_faces,*,method="forward",iterations=None):
    """补全 UV 顶点对应的缺失纹理像素，不填充一般图像内部孔洞。

    Args:
        texture: 纹理数组 (H,W,C)。
        mask: 已知像素掩码 (H,W)。
        vertices: 三维顶点。
        uv: 独立 UV 坐标。
        faces: 原始三角面索引。
        uv_faces: UV 三角面索引。
        method: forward 或 smooth。
        iterations: 可选平滑次数。

    Returns:
        新纹理及 0/255 像素掩码。
    """
    return _native.from_texture(_values(texture),_texture_mask(mask),_values(vertices),_values(uv),
        _indices(faces),_indices(uv_faces),_iterations(method,iterations),True)

def inpaint_vertex_colors(texture,mask,vertices,uv,faces,uv_faces,*,method="forward",iterations=None):
    """将纹理采样为顶点属性并补全缺失顶点。

    Args:
        texture: 纹理数组 (H,W,C)。
        mask: 已知像素掩码。
        vertices: 三维顶点。
        uv: 独立 UV 坐标。
        faces: 几何三角面。
        uv_faces: UV 三角面。
        method: forward 或 smooth。
        iterations: 可选平滑次数。

    Returns:
        顶点颜色及补全状态。
    """
    return _native.from_texture(_values(texture),_texture_mask(mask),_values(vertices),_values(uv),
        _indices(faces),_indices(uv_faces),_iterations(method,iterations),False)

inpaint_features=inpaint_vertex_attributes
propagate_attributes=inpaint_vertex_attributes

def inpaint_face_attributes(vertices, faces, attributes, known, *, method="forward", iterations=None):
    """按共享边传播三角面的连续属性。

    Args:
        vertices: 顶点坐标 (N,3)。
        faces: 三角面索引 (M,3)。
        attributes: 面属性 (M,) 或 (M,C)。
        known: 已知面掩码 (M,)。
        method: forward 或 smooth。
        iterations: 可选平滑次数。

    Returns:
        补全属性与状态。状态 0 未补全、1 原始已知、2 推断。
    """
    a=_values(attributes)
    scalar=a.ndim==1
    if scalar:
        a=a[:,None]
    v,m=_native.inpaint(_values(vertices),_indices(faces),a,_mask(known),
                        _iterations(method,iterations),True)
    return (v[:,0] if scalar else v),m


def inpaint_labels(vertices, faces, labels, known, *, domain="vertex", unknown=-1):
    """通过距离加权投票传播离散标签，保持 int64 精度。

    Args:
        vertices: 顶点坐标 (N,3)。
        faces: 三角面索引 (M,3)。
        labels: 顶点或面的整数标签。
        known: 原始已知标签掩码。
        domain: vertex 或 face。
        unknown: 未观测连通分量的默认标签。

    Returns:
        标签数组与状态。投票平局选择较小标签，已知标签不修改。
    """
    if domain not in ("vertex","face"):
        raise ValueError("domain must be vertex or face")
    labels=np.asarray(labels)
    if labels.dtype.kind not in "iub" or labels.ndim!=1:
        raise ValueError("labels must be a one-dimensional integer array")
    if labels.dtype.kind=="u" and labels.size and int(labels.max())>np.iinfo(np.int64).max:
        raise ValueError("labels exceed int64 range")
    if not isinstance(unknown,(int,np.integer)) or not np.iinfo(np.int64).min<=int(unknown)<=np.iinfo(np.int64).max:
        raise ValueError("unknown must be an int64 integer")
    return _native.inpaint_labels(_values(vertices),_indices(faces),
        np.require(labels,dtype=np.int64,requirements=["C","A"]),_mask(known),
        int(unknown),domain=="face")


def inpaint_probabilities(vertices, faces, probabilities, known, *, domain="vertex",
                          method="forward", iterations=None):
    """补全并归一化多类别概率；未观测连通分量保持零。

    Args:
        vertices: 顶点坐标 (N,3)。
        faces: 三角面索引 (M,3)。
        probabilities: 非负类别概率 (K,C)，已知行总和必须大于零。
        known: 已知行掩码 (K,)。
        domain: vertex 或 face。
        method: forward 或 smooth。
        iterations: 可选平滑次数。

    Returns:
        float32 概率与状态；有效行的类别概率之和为 1。
    """
    p=_values(probabilities)
    mask=_mask(known)
    if p.ndim!=2 or p.shape[1]==0 or mask.shape!=(len(p),):
        raise ValueError("invalid probability or mask shape")
    if domain not in ("vertex","face"):
        raise ValueError("domain must be vertex or face")
    seed=p[mask!=0]
    if not np.isfinite(seed).all() or (seed<0).any():
        raise ValueError("known probabilities must be finite and nonnegative")
    totals=seed.sum(axis=1,dtype=np.float64)
    if (totals<=0).any():
        raise ValueError("known probability sums must be positive")
    normalized=np.zeros_like(p)
    normalized[mask!=0]=seed/totals[:,None]
    out,status=_native.inpaint(_values(vertices),_indices(faces),normalized,mask,
                               _iterations(method,iterations),domain=="face")
    sums=out.sum(axis=1,dtype=np.float64)
    np.divide(out,sums[:,None],out=out,where=sums[:,None]>0)
    return out,status
