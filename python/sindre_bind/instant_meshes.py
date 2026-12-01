"""Native Instant Meshes remeshing. This is not mesh repair."""
import numpy as np
from . import _instant_meshes

def remesh(vertices, faces, **options):
    """Remesh in memory. posy=3 returns triangles, posy=4 returns quads.

    For quad-dominant output (pure_quad=False), upstream irregular polygons
    are represented by triangle fans with the final index repeated in each
    four-index row. Pure quads are the default for posy=4.
    """
    if options.get("posy",4)==4:
        options.setdefault("pure_quad",True)
    v = np.asarray(vertices)
    f = np.asarray(faces)
    if v.ndim != 2 or v.shape[1] != 3 or len(v) < 3 or v.dtype.kind not in "fiu":
        raise ValueError("vertices must be a real (N,3) array")
    if not np.isfinite(v).all() or np.any(np.abs(v.astype(np.float64)) > np.finfo(np.float32).max):
        raise ValueError("vertices must be finite float32-representable values")
    if f.ndim != 2 or f.shape[1] not in (3,4) or not len(f) or f.dtype.kind not in "iu":
        raise ValueError("faces must be an integer triangle or quad array")
    if f.min() < 0 or f.max() >= len(v) or f.max() > np.iinfo(np.int32).max:
        raise ValueError("face indices out of range")
    a,b = _instant_meshes.remesh(np.ascontiguousarray(v,dtype=np.float32),
        np.ascontiguousarray(f,dtype=np.int32), **options)
    if (a.ndim != 2 or a.shape[1] != 3 or not len(a) or not np.isfinite(a).all()
            or b.ndim != 2 or b.shape[1] not in (3,4) or not len(b)
            or b.min() < 0 or b.max() >= len(a)):
        raise RuntimeError("Instant Meshes returned an invalid mesh")
    return a,b
