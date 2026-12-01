"""Instant Meshes 内存重网格接口，不承担网格修复职责。"""
import numpy as np
from . import _instant_meshes

def remesh(vertices, faces, **options):
    """基于原始 Instant Meshes 算法重建网格。

    Args:
        vertices: 有限的 (N, 3) 实数顶点数组，转换为 float32。
        faces: (M, 3) 或 (M, 4) 整数面索引，零基。
        **options: 原生参数，如 target_vertex_count、target_face_count、
            target_edge_length、rosy、posy、pure_quad 和 deterministic。

    Returns:
        独立的新顶点及面索引数组，不修改输入。

    Raises:
        ValueError: 输入形状、索引或参数非法。
        RuntimeError: 原生计算失败或返回无效网格。

    Notes:
        posy=3 返回三角面；posy=4 默认纯四边形。
        pure_quad=False 时，不规则多边形可能由末位索引重复的四列面表示。
        原生计算串行保护上游全局状态，同时释放 Python GIL。
    """
    if options.get("posy",4)==4:
        options.setdefault("pure_quad",True)
    v = np.asarray(vertices)
    f = np.asarray(faces)
    if v.ndim != 2 or v.shape[1] != 3 or len(v) < 3 or v.dtype.kind not in "fiu":
        raise ValueError("vertices must be a real (N,3) array")
    if not np.isfinite(v).all() or np.any(np.abs(v.astype(np.float64)) > np.finfo(np.float32).max):
        raise ValueError("vertices must be finite float32-representable values")
    if f.ndim != 2 or f.shape[1] not in (3,4) or not len(f) or f.dtype.kind not in "iu":
        raise ValueError("faces must be an integer triangle or quad array")
    if f.min() < 0 or f.max() >= len(v) or f.max() > np.iinfo(np.int32).max:
        raise ValueError("face indices out of range")
    a,b = _instant_meshes.remesh(np.ascontiguousarray(v,dtype=np.float32),
        np.ascontiguousarray(f,dtype=np.int32), **options)
    if (a.ndim != 2 or a.shape[1] != 3 or not len(a) or not np.isfinite(a).all()
            or b.ndim != 2 or b.shape[1] not in (3,4) or not len(b)
            or b.min() < 0 or b.max() >= len(a)):
        raise RuntimeError("Instant Meshes returned an invalid mesh")
    return a,b
