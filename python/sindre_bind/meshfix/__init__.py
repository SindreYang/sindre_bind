# -*- coding: utf-8 -*-
"""MeshFix 网格修复库的 Python 封装。

该模块提供修复三角网格（STL、OBJ、PLY、OFF 等格式）的函数，使用 MeshFix 算法。
支持加载/保存网格，修复常见问题（孔洞、小碎片、退化面、自相交、法向翻转），
并在 numpy 数组和网格对象之间转换。

基本用法：
    import meshfix
    import numpy as np

    # 从文件加载网格
    vertices, faces = meshfix.load_mesh("input.stl")

    # 一键修复网格（删除小碎片、填补孔洞、清理）
    vertices_fixed, faces_fixed = meshfix.mesh_fix(vertices, faces)

    # 保存修复后的网格
    meshfix.save_mesh(vertices_fixed, faces_fixed, "output.stl")

    # 或使用上下文管理器进行精细控制
    with meshfix.Mesh(vertices, faces) as mesh:
        mesh.remove_small_components()
        mesh.fill_holes()
        mesh.clean()
        vertices_fixed, faces_fixed = mesh.to_numpy()
"""

import numpy as np
from typing import Tuple, Optional
from . import meshfix as _core


class Mesh:
    """网格对象的上下文管理器，确保正确释放底层 C++ 资源。

    使用 with 语句可自动释放内存，避免手动调用 release_mesh()。

    示例：
        with Mesh(vertices, faces) as mesh:
            mesh.remove_small_components()
            mesh.fill_holes()
            v, f = mesh.to_numpy()
    """

    def __init__(self, vertices: np.ndarray, faces: np.ndarray):
        """从 numpy 数组创建网格对象。

        Args:
            vertices: 顶点坐标数组，形状为 (N, 3)，数据类型 float64。
            faces: 三角形索引数组，形状为 (M, 3)，数据类型 int32，索引从 0 开始。

        Raises:
            RuntimeError: 当创建网格失败时（如数组维度错误或内存不足）。
        """
        self._mesh_id = _core.mesh_from_numpy(vertices, faces)
        if self._mesh_id == -1:
            raise RuntimeError("从 numpy 数组创建网格失败")

    def _require_open(self) -> int:
        if self._mesh_id < 0:
            raise RuntimeError("网格资源已释放")
        return self._mesh_id

    @property
    def id(self) -> int:
        """返回内部网格 ID（用于调试或低级操作）。"""
        return self._mesh_id

    def to_numpy(self) -> Tuple[np.ndarray, np.ndarray]:
        """将网格转换回 numpy 数组。

        Returns:
            (vertices, faces):
                vertices: 顶点数组，形状 (N, 3)，float64。
                faces: 三角形索引数组，形状 (M, 3)，int32。
        """
        return _core.mesh_to_numpy(self._require_open())

    def remove_small_components(self) -> int:
        """删除小的连通分量（孤立组件）。

        Returns:
            被删除的组件数量。若只有一个组件则返回 0。
        """
        return _core.remove_small_components(self._require_open())

    def fill_holes(self) -> bool:
        """填充所有边界孔洞。

        Returns:
            True 如果存在孔洞并尝试填充，否则 False。
            注意：即使返回 True，也可能因几何限制未能完全填充。
        """
        return _core.fill_holes(self._require_open())

    def clean(self) -> bool:
        """清理网格：修复退化面、自相交、法向错误、非流形边。

        Returns:
            True 表示清理过程执行完成（不代表所有问题均已修复），
            False 表示执行过程中发生异常。
        """
        return _core.clean_mesh(self._require_open())

    def flip_normals(self) -> None:
        """翻转所有三角形的法向（使网格内外反转）。"""
        _core.flip_normals(self._require_open())

    def find_closest_boundary_points(self) -> Tuple[bool, int, int, float]:
        """查找最近的一对边界顶点（可能属于不同连通分量）。

        Returns:
            (success, vertex_index1, vertex_index2, distance):
                success: 是否找到有效的一对顶点。
                vertex_index1: 第一个顶点在全局顶点列表中的索引。
                vertex_index2: 第二个顶点在全局顶点列表中的索引。
                distance: 两点之间的欧氏距离。
        """
        return _core.find_closest_between_components(self._require_open())

    def join_vertices(self, v1: int, v2: int) -> bool:
        """通过桥接三角形连接不同连通分量上的两个边界顶点。

        该操作会修改网格拓扑，仅当两个顶点都在边界上时有效。

        Args:
            v1: 第一个顶点索引（全局顶点列表中的位置）。
            v2: 第二个顶点索引。

        Returns:
            True 如果连接成功，否则 False。
        """
        return _core.join_vertices(self._require_open(), v1, v2)

    def release(self) -> None:
        """显式释放底层的网格资源。通常不需要手动调用，使用 with 语句即可。"""
        if hasattr(self, '_mesh_id') and self._mesh_id != -1:
            _core.release_mesh(self._mesh_id)
            self._mesh_id = -1

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()

    def __del__(self):
        self.release()


def mesh_from_numpy(vertices: np.ndarray, faces: np.ndarray) -> int:
    """从 numpy 数组创建网格并返回其 ID。

    建议使用 `Mesh` 上下文管理器以便自动清理资源。

    Args:
        vertices: 顶点坐标数组，形状 (N, 3)，float64。
        faces: 三角形索引数组，形状 (M, 3)，int32，0 基索引。

    Returns:
        网格 ID（非负整数），若失败返回 -1。

    Raises:
        底层 C++ 异常将通过 `exception_wrapper` 转换为 Python 异常。
    """
    return _core.mesh_from_numpy(vertices, faces)


def mesh_to_numpy(mesh_id: int) -> Tuple[np.ndarray, np.ndarray]:
    """将网格 ID 转换为 numpy 数组。

    Args:
        mesh_id: 由 `mesh_from_numpy` 返回的网格 ID。

    Returns:
        (vertices, faces):
            vertices: 顶点数组，形状 (N, 3)，float64。
            faces: 三角形索引数组，形状 (M, 3)，int32。

    Raises:
        RuntimeError: 如果 mesh_id 无效或网格已被释放。
    """
    return _core.mesh_to_numpy(mesh_id)


def remove_small_components(mesh_id: int) -> int:
    """删除网格中的小碎片组件（仅保留最大的连通分量）。

    Args:
        mesh_id: 网格 ID。

    Returns:
        被删除的组件数量。如果只有一个组件，返回 0。
    """
    return _core.remove_small_components(mesh_id)


def fill_holes(mesh_id: int) -> bool:
    """填充网格中的孔洞。

    Args:
        mesh_id: 网格 ID。

    Returns:
        True 如果存在孔洞并尝试填充，否则 False。
    """
    return _core.fill_holes(mesh_id)


def clean_mesh(mesh_id: int) -> bool:
    """清理网格（退化面、自相交、法向错误、非流形）。

    Args:
        mesh_id: 网格 ID。

    Returns:
        True 如果清理过程执行成功，否则 False。
    """
    return _core.clean_mesh(mesh_id)


def flip_normals(mesh_id: int) -> None:
    """翻转整个网格的法向。

    Args:
        mesh_id: 网格 ID。
    """
    _core.flip_normals(mesh_id)


def find_closest_between_components(mesh_id: int) -> Tuple[bool, int, int, float]:
    """查找网格中不同组件之间最近的一对边界点。

    Args:
        mesh_id: 网格 ID。

    Returns:
        (success, idx1, idx2, distance):
            success: 是否找到有效对。
            idx1: 第一个顶点在全局顶点列表中的索引。
            idx2: 第二个顶点索引。
            distance: 欧氏距离。
    """
    return _core.find_closest_between_components(mesh_id)


def join_vertices(mesh_id: int, v1: int, v2: int) -> bool:
    """连接两个顶点（通常用于缝合不同组件）。

    Args:
        mesh_id: 网格 ID。
        v1: 第一个顶点索引。
        v2: 第二个顶点索引。

    Returns:
        True 如果连接成功，否则 False。
    """
    return _core.join_vertices(mesh_id, v1, v2)


def release_mesh(mesh_id: int) -> None:
    """释放网格资源。使用 `Mesh` 上下文管理器时无需手动调用。

    Args:
        mesh_id: 要释放的网格 ID。
    """
    _core.release_mesh(mesh_id)


def mesh_fix(
        vertices: np.ndarray,
        faces: np.ndarray,
        remove_small: bool = True,
        fill_holes: bool = True,
        clean: bool = True,
        join_components: bool = False,
        join_distance_threshold: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """一键自动修复网格。

    全部修复选项关闭时，仅验证输入并返回独立数组，不构建或修改拓扑。
    其他情况下，TMesh 构建时会进行其数据结构所需的拓扑规范化。
    该函数依次执行：删除小孤立组件 -> 填充孔洞 -> 清理几何/拓扑错误
    ；启用组件连接时先连接，再删除小组件及填孔。所有非空网格均执行请求的修复步骤。

    Args:
        vertices: 原始顶点数组，形状 (N, 3)，float64。
        faces: 原始三角形索引数组，形状 (M, 3)，int32。
        remove_small: 是否删除小的孤立组件。
        fill_holes: 是否填充边界孔洞。
        clean: 是否修复退化面、自相交、法向错误、非流形。
        join_components: 是否尝试通过最近的边界点连接不同组件。
        join_distance_threshold: 连接时的最大距离阈值（仅当 join_components=True 时有效）。

    Returns:
        (fixed_vertices, fixed_faces):
            fixed_vertices: 修复后的顶点数组。
            fixed_faces: 修复后的面数组。
    """
    return _core.mesh_fix(
        vertices, faces,
        remove_small, fill_holes, clean,
        join_components, join_distance_threshold
    )


def load_mesh(file_path: str, ext: str = "stl") -> Tuple[np.ndarray, np.ndarray]:
    """从网格文件加载网格为 numpy 数组。

    支持的文件格式：STL (ASCII/二进制)、OBJ、PLY、OFF、VRML、Inventor 等。
    文件格式根据文件扩展名或内容自动识别，`ext` 参数仅在无法自动识别时作为提示。

    Args:
        file_path: 网格文件路径。
        ext: 文件格式提示（如 "stl", "obj", "ply"），默认 "stl"。

    Returns:
        (vertices, faces):
            vertices: 顶点数组，形状 (N, 3)，float64。
            faces: 三角形索引数组，形状 (M, 3)，int32。

    Raises:
        RuntimeError: 文件无法打开、格式不支持或解析失败时抛出。
    """
    return _core.load_mesh(file_path, ext)


def save_mesh(
        vertices: np.ndarray,
        faces: np.ndarray,
        file_path: str,
        ext: str = "stl"
) -> str:
    """将 numpy 数组保存为网格文件。

    文件格式由文件扩展名决定（.stl, .obj, .ply, .off 等）。
    旧版文件接口通过 TMesh 构建网格，可能规范化拓扑；需要无损保存时请使用上层文件读写库。

    Args:
        vertices: 顶点数组，形状 (N, 3)，float64。
        faces: 三角形索引数组，形状 (M, 3)，int32。
        file_path: 输出文件路径。
        ext: 格式提示（通常不需要，扩展名已足够），默认 "stl"。

    Returns:
        状态信息字符串，成功时返回 "网格保存成功"，失败时返回错误描述。
    """
    return _core.save_mesh(vertices, faces, file_path, ext)


def file_fix(
        input_file: str,
        output_file: str,
        file_format: str = ""
) -> str:
    """直接修复网格文件（加载、修复、保存一步完成）。

    该函数会加载文件、执行标准修复（删除小碎片、填孔、几何清理），
    然后将结果保存到输出文件。

    Args:
        input_file: 输入网格文件路径。
        output_file: 输出网格文件路径。
        file_format: 可选的格式提示（如 "stl", "ply"），默认空字符串表示自动检测。

    Returns:
        状态信息字符串，包含修复细节（如删除的小碎片数量）或错误信息。
    """
    return _core.file_fix(input_file, output_file, file_format)


# 导出所有底层函数供高级使用
__all__ = [
    "Mesh",
    "mesh_from_numpy",
    "mesh_to_numpy",
    "remove_small_components",
    "fill_holes",
    "clean_mesh",
    "flip_normals",
    "find_closest_between_components",
    "join_vertices",
    "release_mesh",
    "mesh_fix",
    "load_mesh",
    "save_mesh",
    "file_fix",
]
