"""CPU 表面体素化模块的几何、输入安全与并发回归测试。"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from sindre_bind.voxelize import voxelize_surface


def test_triangle_inside_one_voxel():
    """验证完全位于单个体素内的三角面只标记该体素。"""
    vertices = np.array([[0.1, 0.1, 0.5], [0.9, 0.1, 0.5], [0.1, 0.9, 0.5]])
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    indices = voxelize_surface(vertices, faces, shape=(2, 2, 2))
    np.testing.assert_array_equal(indices, [[0, 0, 0]])


def test_triangle_touching_grid_plane_marks_both_sides():
    """验证三角面恰好落在体素边界时，两侧接触体素均被标记。"""
    vertices = np.array([[1, 0.1, 0.1], [1, 0.9, 0.1], [1, 0.1, 0.9]], dtype=np.float64)
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    indices = voxelize_surface(vertices, faces, shape=(2, 2, 2))
    assert set(map(tuple, indices.tolist())) == {(0, 0, 0), (1, 0, 0)}


def test_origin_and_voxel_size_transform():
    """验证非零原点和非单位体素尺寸的坐标变换。"""
    origin = np.array([10.0, -2.0, 5.0])
    vertices = origin + np.array([[0.2, 0.2, 0.5], [1.8, 0.2, 0.5], [0.2, 1.8, 0.5]])
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    indices = voxelize_surface(vertices, faces, origin=origin, voxel_size=2.0, shape=(2, 2, 2))
    assert len(indices) > 0
    assert np.all((indices >= 0) & (indices < 2))


def test_sparse_and_dense_outputs_match():
    """验证稀疏索引与稠密占用网格表达同一组体素。"""
    vertices = np.array([
        [0.1, 0.1, 0.1], [2.8, 0.1, 0.1], [0.1, 2.8, 0.1],
        [0.1, 0.1, 2.8], [2.8, 2.8, 2.8],
    ])
    faces = np.array([[0, 1, 2], [0, 2, 3], [1, 2, 4]], dtype=np.int64)
    sparse, dense = voxelize_surface(vertices, faces, shape=(3, 3, 3), return_dense=True)
    assert dense.dtype == np.bool_
    assert dense.shape == (3, 3, 3)
    assert int(dense.sum()) == len(sparse)
    assert all(dense[tuple(index)] for index in sparse)


def test_empty_and_outside_inputs_return_empty():
    """验证空面数组及完全位于网格外的三角面返回空结果。"""
    empty = voxelize_surface(np.empty((0, 3)), np.empty((0, 3), dtype=np.int64), shape=(4, 4, 4))
    assert empty.shape == (0, 3)
    vertices = np.array([[5, 5, 5], [6, 5, 5], [5, 6, 5]], dtype=np.float64)
    outside = voxelize_surface(vertices, np.array([[0, 1, 2]]), shape=(2, 2, 2))
    assert outside.shape == (0, 3)


def test_degenerate_triangles_are_ignored():
    """验证零面积三角面不会产生虚假的占用体素。"""
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])
    indices = voxelize_surface(vertices, np.array([[0, 1, 2]], dtype=np.int64), shape=(3, 3, 3))
    assert indices.shape == (0, 3)


def test_duplicate_triangles_do_not_duplicate_voxels():
    """验证重复三角面会去重，不会重复输出体素索引。"""
    vertices = np.array([[0.1, 0.1, 0.5], [0.9, 0.1, 0.5], [0.1, 0.9, 0.5]])
    faces = np.array([[0, 1, 2], [0, 1, 2], [2, 1, 0]], dtype=np.int64)
    indices = voxelize_surface(vertices, faces, shape=(2, 2, 2))
    np.testing.assert_array_equal(indices, [[0, 0, 0]])


def test_concurrent_calls_are_independent():
    """验证并发调用使用独立状态且输出确定。"""
    vertices = np.array([[0.1, 0.1, 0.5], [2.9, 0.1, 0.5], [0.1, 2.9, 0.5]])
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    expected = voxelize_surface(vertices, faces, shape=(3, 3, 2))
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(
            lambda _: voxelize_surface(vertices, faces, shape=(3, 3, 2)),
            range(8),
        ))
    for result in results:
        np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    "vertices,faces",
    [
        (np.zeros((3, 2)), np.array([[0, 1, 2]], dtype=np.int64)),
        (np.zeros((3, 3)), np.array([[0, 1, 3]], dtype=np.int64)),
        (np.zeros((3, 3)), np.array([[0.0, 1.0, 2.0]])),
        (np.array([[0, 0, 0], [np.nan, 0, 0], [0, 1, 0]]), np.array([[0, 1, 2]])),
    ],
)
def test_invalid_mesh_inputs_are_rejected(vertices, faces):
    """验证非法顶点形状、面索引类型、越界和非有限坐标。

    Args:
        vertices: 测试顶点。
        faces: 测试三角面。
    """
    with pytest.raises((ValueError, TypeError)):
        voxelize_surface(vertices, faces, shape=(2, 2, 2))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"shape": (0, 2, 2)},
        {"shape": (2, 2)},
        {"shape": (2, 2, 2.5)},
        {"shape": (True, 2, 2)},
        {"shape": (8_388_609, 1, 1)},
        {"shape": (2, 2, 2), "voxel_size": 0},
        {"shape": (2, 2, 2), "origin": (0, np.inf, 0)},
    ],
)
def test_invalid_grid_parameters_are_rejected(kwargs):
    """验证网格尺寸、体素大小和原点参数错误。

    Args:
        kwargs: 传入体素化函数的非法参数。
    """
    with pytest.raises((ValueError, TypeError)):
        voxelize_surface(np.empty((0, 3)), np.empty((0, 3), dtype=np.int64), **kwargs)


def test_resource_budgets_are_enforced():
    """验证 SAT 候选次数和稠密数组分配均受资源预算限制。"""
    vertices = np.array([[0, 0, 0.5], [2, 0, 0.5], [0, 2, 0.5]], dtype=np.float64)
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    with pytest.raises((ValueError, RuntimeError), match="max_candidate_tests"):
        voxelize_surface(vertices, faces, shape=(3, 3, 2), max_candidate_tests=1)
    with pytest.raises(ValueError, match="max_dense_voxels"):
        voxelize_surface(vertices, faces, shape=(3, 3, 2), return_dense=True, max_dense_voxels=1)
