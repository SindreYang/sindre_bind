"""使用内置 xatlas 原生算法生成 UV 图集。"""
import numpy as np

from . import _xatlas

ChartOptions = _xatlas.ChartOptions
PackOptions = _xatlas.PackOptions
ChartType = _xatlas.ChartType
Chart = _xatlas.Chart

def _indices(values, count, width=3):
    """验证零基索引并转换为连续 uint32 数组。

    Args:
        values: 输入索引数组。
        count: 顶点数量。
        width: 每行索引数，默认 3。

    Returns:
        连续 uint32 索引数组。
    """
    a = np.asarray(values)
    if a.ndim != 2 or a.shape[1] != width or not len(a):
        raise ValueError("indices must be a nonempty (N, 3) array")
    if a.dtype.kind not in "iu":
        raise ValueError("indices must be integers")
    if a.min() < 0 or a.max() >= count or a.max() > np.iinfo(np.uint32).max:
        raise ValueError("indices out of range")
    return np.ascontiguousarray(a, dtype=np.uint32)

def _coords(values, width):
    """验证坐标形状及有限性。

    Args:
        values: 实数坐标数组。
        width: 每行坐标分量数。

    Returns:
        连续 float32 坐标数组。
    """
    a = np.asarray(values)
    if a.ndim != 2 or a.shape[1] != width or not len(a):
        raise ValueError(f"expected nonempty (N, {width}) array")
    if a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError("coordinates must be real and finite")
    if np.any(np.abs(a.astype(np.float64)) > np.finfo(np.float32).max):
        raise ValueError("coordinates exceed float32 range")
    return np.ascontiguousarray(a, dtype=np.float32)

def parametrize(positions, indices, normals=None, uvs=None):
    """生成单个网格的 UV 参数化结果。

    Args:
        positions: (N, 3) 有限实数顶点坐标。
        indices: (M, 3) 零基整数三角面。
        normals: 可选 (N, 3) 顶点法线。
        uvs: 可选 (N, 2) 初始 UV。

    Returns:
        顶点映射、新三角面索引及 UV 坐标数组。

    Raises:
        ValueError: 输入不符合形状或数值范围约束。
        RuntimeError: 原生图集生成失败。
    """
    a = Atlas()
    a.add_mesh(positions, indices, normals, uvs)
    a.generate()
    return a.get_mesh(0)

class Atlas(_xatlas.Atlas):
    """可重复生成的 UV 图集，不修改原始网格。"""

    def add_mesh(self, positions, indices, normals=None, uvs=None):
        """添加待参数化三角网格。

        Args:
            positions: (N, 3) 实数顶点坐标。
            indices: (M, 3) 零基整数三角面。
            normals: 可选 (N, 3) 顶点法线。
            uvs: 可选 (N, 2) 初始 UV。
        """
        p = _coords(positions, 3)
        f = _indices(indices, len(p))
        n = None if normals is None else _coords(normals, 3)
        u = None if uvs is None else _coords(uvs, 2)
        return super().add_mesh(p, f, n, u)

    def add_uv_mesh(self, uvs, indices, face_materials=None):
        """添加已有 UV 的网格以进行图集打包。

        Args:
            uvs: (N, 2) 有限实数 UV 坐标。
            indices: (M, 3) 零基整数三角面。
            face_materials: 可选长度 M 的非负整数材质编号。
        """
        u = _coords(uvs, 2)
        f = _indices(indices, len(u))
        if face_materials is not None:
            m = np.asarray(face_materials)
            if m.dtype.kind not in "iu" or m.ndim != 1 or len(m) != len(f):
                raise ValueError("face_materials must contain one integer per face")
            if m.min() < 0 or m.max() > np.iinfo(np.uint32).max:
                raise ValueError("face material ID out of range")
            # Upstream checkShape expects a vector with last dimension 1.
            face_materials = np.ascontiguousarray(m.reshape(-1, 1), dtype=np.uint32)
        return super().add_uv_mesh(u, f, face_materials)
