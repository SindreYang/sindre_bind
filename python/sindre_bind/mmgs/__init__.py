"""MMGS 保特征三角曲面重网格化接口。"""
import numpy as np
from . import _mmgs


def _ids(value, shape):
    """转换为连续 int64 索引数组。
    
    Args:
        value: 索引数据或 None。
        shape: 空数组的形状。
    
    Returns:
        连续整数数组。
    
    Raises:
        ValueError: 类型非整数或超出 int64 范围时。
    """
    if value is None:
        return np.empty(shape, dtype=np.int64)
    a = np.asarray(value)
    if a.size == 0:
        return np.empty(shape, dtype=np.int64)
    if a.dtype.kind not in "iu" or (a.dtype.kind == "u" and np.any(a > np.iinfo(np.int64).max)):
        raise ValueError("Indices must be integers in int64 range")
    return np.ascontiguousarray(a, dtype=np.int64)


def _real(value):
    """转换实数数据为连续 float64 数组。
    
    Args:
        value: 实数数组。
    
    Returns:
        连续双精度数组。
    
    Raises:
        ValueError: 数据类型不是实数时。
    """
    a = np.asarray(value)
    if a.dtype.kind not in "iuf":
        raise ValueError("Expected real numeric array")
    return np.ascontiguousarray(a, dtype=np.float64)


def remesh(vertices, faces, *, hmin=None, hmax=None, hausd=None, hgrad=None,
           hsiz=None, feature_angle=30.0, anisotropic=False, metric=None,
           fixed_vertices=None, feature_edges=None, required_edges=None,
           memory_mb=512, noinsert=False, noswap=False, nomove=False):
    """使用 MMGS 对三角曲面进行保特征重网格化。
    
    Args:
        vertices: (N, 3) 有限顶点坐标。
        faces: (M, 3) 零基整数三角面。
        hmin: 最小目标边长。
        hmax: 最大目标边长。
        hausd: 几何逼近容差。
        hgrad: 网格尺寸渐变系数。
        hsiz: 全局目标尺寸，不与 metric 同时使用。
        feature_angle: 自动锐边检测角度，单位度，None 禁用。
        anisotropic: 是否启用各向异性尺寸场。
        metric: (N,) 标量尺寸或 (N, 6) 正定张量，顺序 m11、m12、m13、m22、m23、m33。
        fixed_vertices: 必须保留的原顶点索引。
        feature_edges: (E, 2) 锐边索引。
        required_edges: (E, 2) 必须保留的边索引。
        memory_mb: 原生内存预算，单位 MB。
        noinsert: 禁止插入与删除点。
        noswap: 禁止换边。
        nomove: 禁止移动点。
    
    Returns:
        新的顶点与零基三角面数组，不修改输入。
    
    Raises:
        ValueError: 数组、索引或选项不符合约定时。
        RuntimeError: 原生算法失败或资源不足时。
    
    Notes:
        长度使用模型单位；可能改变拓扑与索引。不是自相交修复算法；原生调用串行执行。复杂各向异性场推荐 hgrad=1.5。
    """
    if not isinstance(memory_mb,(int,np.integer)) or isinstance(memory_mb,(bool,np.bool_)):
        raise ValueError("memory_mb must be an integer")
    options = {"mem":int(memory_mb),"angle":int(feature_angle is not None),
               "anisosize":int(bool(anisotropic)),"noinsert":int(bool(noinsert)),
               "noswap":int(bool(noswap)),"nomove":int(bool(nomove))}
    for key,value in (("hmin",hmin),("hmax",hmax),("hausd",hausd),("hgrad",hgrad),
                      ("hsiz",hsiz),("ar",feature_angle)):
        if value is not None:
            options[key]=float(value)
    return _mmgs.remesh(_real(vertices),_ids(faces,(0,3)),_ids(fixed_vertices,(0,)),
                       _ids(feature_edges,(0,2)),_ids(required_edges,(0,2)),
                       np.empty(0,dtype=np.float64) if metric is None else _real(metric),options)


__all__=["remesh"]
