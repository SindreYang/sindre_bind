"""libvoxelize CPU 表面体素化性能基准示例。"""

from time import perf_counter

import numpy as np

from sindre_bind.geometry.voxelize import voxelize_surface


def make_sphere_mesh(segments=160, rings=80):
    """构造用于基准测试的三角球面网格。

    Args:
        segments: 经线方向分段数。
        rings: 纬线方向分段数。

    Returns:
        tuple[np.ndarray, np.ndarray]: 球面顶点与三角面。
    """
    vertices = []
    for ring in range(rings + 1):
        phi = np.pi * ring / rings
        for segment in range(segments):
            theta = 2.0 * np.pi * segment / segments
            vertices.append((
                np.sin(phi) * np.cos(theta),
                np.sin(phi) * np.sin(theta),
                np.cos(phi),
            ))
    faces = []
    for ring in range(rings):
        for segment in range(segments):
            a = ring * segments + segment
            b = ring * segments + (segment + 1) % segments
            c = (ring + 1) * segments + segment
            d = (ring + 1) * segments + (segment + 1) % segments
            if ring > 0:
                faces.append((a, b, c))
            if ring < rings - 1:
                faces.append((b, d, c))
    return np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def main():
    """运行球面网格的 CPU 体素化基准并打印耗时与占用数量。"""
    vertices, faces = make_sphere_mesh()
    start = perf_counter()
    occupied = voxelize_surface(
        vertices,
        faces,
        origin=(-1.05, -1.05, -1.05),
        voxel_size=0.02,
        shape=(105, 105, 105),
    )
    elapsed = perf_counter() - start
    print({
        "vertices": len(vertices),
        "faces": len(faces),
        "occupied_voxels": len(occupied),
        "seconds": round(elapsed, 6),
    })


if __name__ == "__main__":
    main()
