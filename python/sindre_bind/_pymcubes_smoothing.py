"""PyMCubes 平滑算法的低开销 CPU 封装；仅调用时加载 SciPy。

参考 PyMCubes mcubes/smoothing.py，blob 481624c49d933b5202f6d4188d7b7fdbc8dcb02b。
保留其距离场、二阶差分能量与投影 Jacobi 迭代，向量化稀疏矩阵构造。
上游 BSD-3-Clause 许可见 src/pymcubes/upstream/LICENSE。
"""
import numpy as np


def _scipy():
    """按需加载 SciPy，基础等值面提取不依赖 SciPy。"""
    try:
        from scipy import ndimage, sparse
    except ImportError as exc:
        raise ImportError("Smoothing requires scipy; install sindre_bind[smoothing]") from exc
    return ndimage,sparse


def _binary(volume):
    """校验并生成二值掩码。

    Args:
        volume: 二维或三维二值输入。
    """
    a=np.asarray(volume)
    if a.ndim not in (2,3) or min(a.shape)<1 or a.dtype.kind not in "biuf":
        raise ValueError("volume must be a nonempty 2D or 3D binary array")
    if a.dtype.kind!="b" and not np.all((a==0)|(a==1)):
        raise ValueError("volume must contain only 0 and 1")
    return a.astype(bool,copy=False)


def _distance(mask, ndi):
    """计算内正外负的体素距离场，常量场保持常量。

    Args:
        mask: 二值掩码。
        ndi: SciPy ndimage 模块。
    """
    if not mask.any():
        return np.full(mask.shape,-.5,dtype=np.float64)
    if mask.all():
        return np.full(mask.shape,.5,dtype=np.float64)
    distance=ndi.distance_transform_edt(mask)
    distance-=.5
    outside=ndi.distance_transform_edt(~mask)
    np.subtract(.5,outside,out=outside)
    np.copyto(distance,outside,where=~mask)
    return distance


def signed_distance_function(volume, band_radius=4):
    """计算二值体素的有符号距离近似及窄带掩码。

    Args:
        volume: 二值二维或三维数组，内部为 1。
        band_radius: 非负有限窄带半径，单位为体素。

    Returns:
        (distance, border, band)，内正外负，边界和窄带为布尔数组。
    """
    if not np.isscalar(band_radius) or not np.isfinite(band_radius) or band_radius<0:
        raise ValueError("band_radius must be finite and nonnegative")
    a=_binary(volume)
    ndi,_=_scipy()
    d=_distance(a,ndi)
    if a.all() or not a.any():
        empty=np.zeros(a.shape,dtype=bool)
        return d,empty,empty.copy()
    abs_d=np.abs(d)
    return d,abs_d<1,abs_d<=band_radius


def smooth_gaussian(volume, sigma=3):
    """以高斯滤波平滑二值体素的零等值面。

    Args:
        volume: 二值二维或三维数组。
        sigma: 非负有限高斯标准差，单位为体素，可按轴指定。

    Returns:
        float64 平滑标量场，可在阈值 0 提取等值面。
    """
    a=_binary(volume)
    s=np.asarray(sigma,dtype=np.float64)
    if s.ndim>1 or (s.ndim==1 and len(s)!=a.ndim) or not np.isfinite(s).all() or (s<0).any():
        raise ValueError("sigma must be finite nonnegative scalar or one value per axis")
    if np.any(s>100):
        raise ValueError("sigma exceeds supported limit 100 voxels")
    ndi,_=_scipy()
    return ndi.gaussian_filter(a.astype(np.float64)-.5,sigma=float(s) if s.ndim==0 else tuple(s))


def _quadratic(band, sparse):
    """向量化构造二阶差分矩阵的 D.T @ D。

    Args:
        band: 窄带掩码。
        sparse: SciPy sparse 模块。
    """
    coords=np.nonzero(band)
    n=len(coords[0])
    ids=np.arange(n,dtype=np.int32)
    index=np.full(band.shape,-1,dtype=np.int32)
    index[coords]=ids
    rows=[]; cols=[]; vals=[]
    for axis,dim in enumerate(band.shape):
        row=ids*band.ndim+axis
        diag=np.zeros(n,dtype=np.float64)
        for delta in (-1,1):
            neighbor=list(coords)
            neighbor[axis]=coords[axis]+delta
            valid=(neighbor[axis]>=0)&(neighbor[axis]<dim)
            selected=np.flatnonzero(valid)
            adjacent=index[tuple(q[valid] for q in neighbor)]
            present=adjacent>=0
            selected=selected[present]
            adjacent=adjacent[present]
            rows.append(row[selected]); cols.append(adjacent)
            vals.append(np.ones(len(selected),dtype=np.float64))
            diag[selected]-=1
        rows.append(row); cols.append(ids); vals.append(diag)
    d=sparse.coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),
                        shape=(band.ndim*n,n)).tocsr()
    d.eliminate_zeros()
    return (d.T@d).tocsr()


def smooth_constrained(volume, band_radius=4, max_iters=500, rel_tol=1e-6,
                       *, max_band_voxels=500000):
    """在距离场窄带中执行保留内外符号的二阶约束平滑。

    Args:
        volume: 二值二维或三维数组。
        band_radius: 窄带半径，单位为体素。
        max_iters: 最大迭代次数，范围 0 到 10000。
        rel_tol: 相对能量收敛阈值。
        max_band_voxels: 窄带优化变量数上限，避免稀疏矩阵过大。

    Returns:
        float64 标量场，使用零等值面提取。常量场不产生虚假表面。

    Raises:
        ValueError: 参数或优化变量数不符合安全限制。
    """
    if not isinstance(max_iters,(int,np.integer)) or not 0<=max_iters<=10000:
        raise ValueError("max_iters must be in [0,10000]")
    if not np.isscalar(rel_tol) or not np.isfinite(rel_tol) or not 0<=rel_tol<1:
        raise ValueError("rel_tol must be in [0,1)")
    if not isinstance(max_band_voxels,(int,np.integer)) or not 1<=max_band_voxels<=10000000:
        raise ValueError("invalid max_band_voxels")
    distance,_,band=signed_distance_function(volume,band_radius)
    n=np.count_nonzero(band)
    if n==0 or max_iters==0:
        return distance
    if n>max_band_voxels:
        raise ValueError("constrained smoothing band exceeds max_band_voxels")
    _,sparse=_scipy()
    q=_quadratic(band,sparse)
    x=distance[band].copy()
    upper=np.where(x<0,x,np.inf)
    lower=np.where(x>0,x,-np.inf)
    upper[np.abs(upper)<1]=0
    lower[np.abs(lower)<1]=0
    diag=q.diagonal()
    inverse=np.divide(1.,diag,out=np.zeros_like(diag),where=diag>0)
    energy=float(x@q.dot(x))*.5
    tolerance=1-(1-rel_tol)**10
    for i in range(max_iters):
        x-=.5*inverse*q.dot(x)
        np.maximum(x,lower,out=x)
        np.minimum(x,upper,out=x)
        if (i+1)%10==0:
            current=float(x@q.dot(x))*.5
            if energy<=0 or (energy-current)/energy<tolerance:
                break
            energy=current
    if not np.isfinite(x).all():
        raise RuntimeError("constrained smoothing produced nonfinite values")
    distance[band]=x
    return distance


def smooth(volume, method="auto", **kwargs):
    """选择高斯或约束平滑，不隐式安装依赖。

    Args:
        volume: 二值二维或三维数组。
        method: auto、gaussian 或 constrained。auto 对不超过 64³
            个体素的小数组选择 constrained，其他数组选择 gaussian。
        **kwargs: 传入所选算法的参数。

    Returns:
        float64 零等值面标量场。
    """
    a=_binary(volume)
    if method=="auto":
        method="constrained" if a.size<=64**3 else "gaussian"
    if method=="gaussian":
        return smooth_gaussian(a,**kwargs)
    if method=="constrained":
        return smooth_constrained(a,**kwargs)
    raise ValueError("method must be auto, gaussian or constrained")
