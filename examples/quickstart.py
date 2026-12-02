"""sindre_bind 最小端到端示例。

安装库后从仓库根目录运行 python examples/quickstart.py，
默认输出至 example_output。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from sindre_bind import crypto
from sindre_bind.optimization import gco
from sindre_bind.geometry.meshfix import MeshFix


def run_crypto(output_dir: Path) -> None:
    """演示字节及文件认证加密往返。
    
    Args:
        output_dir: 示例输出目录。
    """
    cipher = crypto.Crypto("demo-password")
    message = b"sindre_bind quickstart"
    encrypted = cipher.encrypt_memory(message)
    assert cipher.decrypt_memory(encrypted) == message

    source = output_dir / "message.txt"
    encrypted_file = output_dir / "message.enc"
    restored = output_dir / "message.restored.txt"
    source.write_bytes(message)
    cipher.encrypt_file(source, encrypted_file)
    cipher.decrypt_file(encrypted_file, restored)
    assert restored.read_bytes() == message
    print(f"crypto: encrypted and restored {len(message)} bytes")


def run_graph_cut() -> None:
    """演示四节点通用图的二值标签优化。"""
    edges = np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int32)
    edge_weights = np.array([3, 10, 1], dtype=np.int32)
    unary_cost = np.array([[2, 8], [7, 3], [8, 2], [6, 4]], dtype=np.int32)
    smooth_cost = np.array([[0, 1], [1, 0]], dtype=np.int32)
    labels = gco.cut_general_graph(edges, edge_weights, unary_cost, smooth_cost)
    print(f"gco: labels={labels.tolist()}")


def run_meshfix(output_dir: Path) -> None:
    """演示四面体修复并由调用方保存网格。
    
    Args:
        output_dir: 示例输出目录。
    """
    vertices = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64
    )
    faces = np.array(
        [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]], dtype=np.int32
    )
    mesh = MeshFix(vertices, faces)
    mesh.fill_holes()
    fixed_vertices, fixed_faces = mesh.to_numpy()
    mesh_path = output_dir / "tetrahedron.fixed.npz"
    np.savez(mesh_path, vertices=fixed_vertices, faces=fixed_faces)
    print(
        "meshfix: saved "
        f"{len(fixed_vertices)} vertices and {len(fixed_faces)} faces to {mesh_path}"
    )


def main() -> None:
    """解析输出目录并执行各示例。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("example_output"),
        help="directory for generated demo files (default: example_output)",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    run_crypto(args.output)
    run_graph_cut()
    run_meshfix(args.output)
    print("quickstart: all examples completed")


if __name__ == "__main__":
    main()
