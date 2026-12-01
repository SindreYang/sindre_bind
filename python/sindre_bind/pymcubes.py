"""CPU 等值面提取与可选体素平滑，坐标顺序与 NumPy 数组轴一致。"""
import numpy as np
from ._pymcubes import marching_cubes as _marching_cubes
from ._pymcubes_smoothing import smooth, smooth_gaussian, smooth_constrained, signed_distance_function

__all__ = ["marching_cubes", "sdf_to_mesh", "tsdf_to_mesh", "voxel_to_mesh",
           "occupancy_to_mesh", "volume_to_mesh", "marching_cubes_func", "labels_to_mesh", "smooth", "smooth_gaussian",
           "smooth_constrained", "signed_distance_function"]

def marching_cubes(volume, level=0.0, *, spacing=(1., 1., 1.), origin=(0., 0., 0.)):
    """从三维标量场提取指定等值面，不执行网格修复。

    Args:
        volume: 三维有限实数或布尔数组。
        level: 等值面阈值，使用 double 精度。
        spacing: 三个轴的正体素间距。
        origin: 三个轴的原点坐标。

    Returns:
        独立的 float64 顶点 (V,3) 与 int64 三角面 (F,3)。
    """
    spacing = np.asarray(spacing, dtype=np.float64)
    origin = np.asarray(origin, dtype=np.float64)
    if (spacing.shape != (3,) or origin.shape != (3,) or
            not np.isfinite(spacing).all() or not np.isfinite(origin).all() or
            np.any(spacing <= 0)):
        raise ValueError("spacing must be positive and finite; origin must be finite (3,)")
    v, f = _marching_cubes(np.require(np.asarray(volume),requirements=["A"]), level)
    with np.errstate(over="raise", invalid="raise"):
        v *= spacing
        v += origin
    return v, f

def sdf_to_mesh(sdf, level=0.0, **kwargs):
    """从有符号距离场提取网格。

    Args:
        sdf: 三维有符号距离场。
        level: 等值面阈值。
        **kwargs: 传给 marching_cubes 的坐标参数。

    Returns:
        顶点与三角面数组。
    """
    return marching_cubes(sdf, level, **kwargs)

tsdf_to_mesh = sdf_to_mesh
volume_to_mesh = marching_cubes

def voxel_to_mesh(voxels, **kwargs):
    """提取二值占据体素的 0.5 等值面。

    Args:
        voxels: 有限三维数值或布尔数组，非零表示占据。
        **kwargs: 传给 marching_cubes 的坐标参数。

    Returns:
        顶点与三角面数组。
    """
    voxels = np.asarray(voxels)
    if voxels.dtype.kind not in "biuf" or (voxels.dtype.kind=="f" and not np.isfinite(voxels).all()):
        raise ValueError("voxels must be finite real numeric or boolean")
    return marching_cubes(voxels.astype(bool,copy=False), 0.5, **kwargs)

def occupancy_to_mesh(occupancy, level=0.5, **kwargs):
    """从连续占据场提取指定等值面。

    Args:
        occupancy: 三维占据概率或标量数组。
        level: 等值面阈值。
        **kwargs: 坐标参数。

    Returns:
        顶点与三角面数组。
    """
    return marching_cubes(occupancy, level, **kwargs)

def labels_to_mesh(labels, values=None, **kwargs):
    """逐个提取离散标签的二值等值面。

    Args:
        labels: 三维整数标签数组。
        values: 指定标签列表；默认全部非零标签。
        **kwargs: 坐标参数。

    Returns:
        标签到 (vertices, faces) 的字典。
    """
    labels = np.asarray(labels)
    if labels.dtype.kind not in "iub" or labels.ndim != 3:
        raise ValueError("labels must be a 3D integer array")
    if values is None:
        values = np.unique(labels)
        values = values[values != 0]
    values = np.asarray(values)
    if values.ndim != 1 or (values.size and values.dtype.kind not in "iub"):
        raise ValueError("values must be a one-dimensional integer array")
    return {int(label): voxel_to_mesh(labels == label, **kwargs) for label in values}

def marching_cubes_func(lower, upper, shape, function, level=0.0):
    """采样向量化函数并提取规则网格上的等值面。

    Args:
        lower: 三维采样下界。
        upper: 三维采样上界。
        shape: 三个轴的采样点数，均至少为 2。
        function: 支持 NumPy 广播的标量场函数。
        level: 等值面阈值。

    Returns:
        物理坐标中的顶点与三角面。
    """
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    if lower.shape != (3,) or upper.shape != (3,) or not np.isfinite([lower, upper]).all() or np.any(upper <= lower):
        raise ValueError("bounds must be finite, strictly increasing (3,) vectors")
    shape = tuple(shape)
    if len(shape) != 3 or any(not isinstance(n, (int, np.integer)) or n < 2 for n in shape):
        raise ValueError("shape must contain three integer dimensions >= 2")
    axes = [np.linspace(a, b, n) for a, b, n in zip(lower, upper, shape)]
    x, y, z = np.meshgrid(*axes, indexing="ij", sparse=True)
    volume = np.broadcast_to(function(x, y, z), shape)
    return marching_cubes(volume, level, spacing=(upper-lower)/(np.asarray(shape)-1), origin=lower)
