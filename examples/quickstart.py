"""A small end-to-end demo for sindre_bind.

Run from the repository root after installing the package::

    python examples/quickstart.py

The demo writes its generated files to ``example_output`` by default.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from sindre_bind import crypto, meshfix
from sindre_bind.optimization import gco


def run_crypto(output_dir: Path) -> None:
    """Encrypt/decrypt bytes and a file with authenticated encryption."""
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
    """Assign four sites to one of two labels using a general graph."""
    edges = np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int32)
    edge_weights = np.array([3, 10, 1], dtype=np.int32)
    unary_cost = np.array([[2, 8], [7, 3], [8, 2], [6, 4]], dtype=np.int32)
    smooth_cost = np.array([[0, 1], [1, 0]], dtype=np.int32)
    labels = gco.cut_general_graph(edges, edge_weights, unary_cost, smooth_cost)
    print(f"gco: labels={labels.tolist()}")


def run_meshfix(output_dir: Path) -> None:
    """Repair a small tetrahedron and save it as PLY."""
    vertices = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64
    )
    faces = np.array(
        [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]], dtype=np.int32
    )
    fixed_vertices, fixed_faces = meshfix.mesh_fix(vertices, faces)
    mesh_path = output_dir / "tetrahedron.fixed.ply"
    meshfix.save_mesh(fixed_vertices, fixed_faces, str(mesh_path))
    if not mesh_path.is_file():
        raise RuntimeError(f"meshfix did not create {mesh_path}")
    print(
        "meshfix: saved "
        f"{len(fixed_vertices)} vertices and {len(fixed_faces)} faces to {mesh_path}"
    )


def main() -> None:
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
