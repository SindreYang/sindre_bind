"""基于 Triangle-Box SAT 的 CPU 三角网格表面体素化接口。"""

from operator import index as _index

import numpy as np

from ._libvoxelize import voxelize_surface as _voxelize_surface

__all__ = ["voxelize_surface"]


def voxelize_surface(
    vertices,
    faces,
    origin=(0.0, 0.0, 0.0),
    voxel_size=1.0,
    shape=None,
    *,
    return_dense=False,
    max_candidate_tests=10_000_000,
    max_dense_voxels=10_000_000,
):
    """将三角网格表面体素化，返回稀疏索引或稀疏与稠密双结果。

    每个体素以 origin + index * voxel_size 为最小角点，体素中心位于
    origin + (index + 0.5) * voxel_size。算法只标记与三角面相交的体素，
    不执行内部填充，不修改输入网格。

    Args:
        vertices: 网格顶点，形状为 (V,3) 的实数数组。
        faces: 三角面索引，形状为 (F,3) 的整数数组。
        origin: 体素网格最小角点，有限的 (3,) 坐标。
        voxel_size: 立方体体素边长，必须为有限正数。
        shape: 三个轴的体素数量，均为 [1,2^23] 范围内的正整数，以保证 float SAT 半体素精度。
        return_dense: True 时同时返回稠密 bool 占用网格。
        max_candidate_tests: 所有三角面允许执行的最大 SAT 候选次数。
        max_dense_voxels: 稠密结果允许分配的最大体素数。

    Returns:
        return_dense=False 时返回按字典序排序的 (K,3) int64 体素索引。
        return_dense=True 时返回 (indices, occupancy)，occupancy 为三维 bool 数组。

    Raises:
        ValueError: 输入形状、索引、网格尺寸或资源预算无效。
        TypeError: 顶点或面索引数据类型不符合要求。
        OverflowError: 输入坐标转换超出上游 float SAT 算法范围。
    """
    if shape is None:
        raise ValueError("shape 必须指定为三个正整数")
    try:
        dimensions = tuple(shape)
    except TypeError as exc:
        raise ValueError("shape 必须是包含三个正整数的序列") from exc
    if len(dimensions) != 3:
        raise ValueError("shape 必须包含三个维度")
    normalized_shape = []
    for value in dimensions:
        if isinstance(value, (bool, np.bool_)):
            raise ValueError("shape 维度必须是整数，不能是布尔值")
        try:
            dimension = _index(value)
        except TypeError as exc:
            raise ValueError("shape 维度必须是整数") from exc
        if dimension <= 0:
            raise ValueError("shape 维度必须大于零")
        normalized_shape.append(dimension)

    origin_array = np.asarray(origin, dtype=np.float64)
    if origin_array.shape != (3,) or not np.isfinite(origin_array).all():
        raise ValueError("origin 必须是有限的 (3,) 坐标")
    for name, value in (
        ("max_candidate_tests", max_candidate_tests),
        ("max_dense_voxels", max_dense_voxels),
    ):
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(name + " 必须是正整数")
        try:
            integer = _index(value)
        except TypeError as exc:
            raise ValueError(name + " 必须是正整数") from exc
        if integer <= 0:
            raise ValueError(name + " 必须是正整数")
        if name == "max_candidate_tests":
            max_candidate_tests = integer
        else:
            max_dense_voxels = integer
    if not isinstance(return_dense, (bool, np.bool_)):
        raise ValueError("return_dense 必须是布尔值")

    return _voxelize_surface(
        np.asarray(vertices),
        np.asarray(faces),
        origin_array,
        float(voxel_size),
        tuple(normalized_shape),
        bool(return_dense),
        max_candidate_tests,
        max_dense_voxels,
    )
