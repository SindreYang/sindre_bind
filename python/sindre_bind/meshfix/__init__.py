"""MeshFix native mesh repair. NumPy arrays in, NumPy arrays out.

MeshFix owns its native resource automatically. Construction copies and validates
arrays without normalizing topology; the first algorithm builds TMesh, which
requires consistent orientation and manifold connectivity. File IO belongs to
the caller. Operations retain the GIL because TMesh has global kernel state.
"""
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
    """Convenience entry point for explicit comprehensive repair.

    No options enabled: return independent, unchanged arrays. Otherwise execute
    only the requested algorithms (join, remove, fill, clean, in that order),
    plus the topology normalization necessary to build TMesh.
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
