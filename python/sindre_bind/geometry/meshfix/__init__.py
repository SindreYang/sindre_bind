"""MeshFix 网格修复接口，输入输出均为 NumPy 数组。

首次原生操作建立 TMesh 拓扑；原生操作保留 GIL，文件读写由调用方负责。"""
from .meshfix import MeshFix


def mesh_fix(
    vertices,
    faces,
    remove_small=True,
    fill_holes=True,
    clean=True,
    join_components=False,
    join_distance_threshold=0.5,
):
    """按显式选项执行网格修复。
    
    Args:
        vertices: (N, 3) 顶点坐标。
        faces: (M, 3) 零基整数三角面。
        remove_small: 是否删除小组件。
        fill_holes: 是否补洞。
        clean: 是否清理退化面和自相交。
        join_components: 是否连接组件。
        join_distance_threshold: 组件连接距离阈值。
    
    Returns:
        独立的顶点和面数组。
    
    Raises:
        ValueError: 输入或参数无效时。
        RuntimeError: 原生修复失败时。
    
    Notes:
        按连接、删除、补洞、清理顺序运行；全部关闭时返回独立的未修改数组。
    """
    mesh = MeshFix(vertices, faces)
    mesh.repair(
        remove_small=remove_small,
        fill_holes=fill_holes,
        clean=clean,
        join_components=join_components,
        join_distance_threshold=join_distance_threshold,
    )
    return mesh.to_numpy()


__all__ = ["MeshFix", "mesh_fix"]
