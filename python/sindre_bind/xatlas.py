"""UV atlas generation using the bundled xatlas-python C++ backend."""
import numpy as np

from . import _xatlas

ChartOptions = _xatlas.ChartOptions
PackOptions = _xatlas.PackOptions
ChartType = _xatlas.ChartType
Chart = _xatlas.Chart

def _indices(values, count, width=3):
    a = np.asarray(values)
    if a.ndim != 2 or a.shape[1] != width or not len(a):
        raise ValueError("indices must be a nonempty (N, 3) array")
    if a.dtype.kind not in "iu":
        raise ValueError("indices must be integers")
    if a.min() < 0 or a.max() >= count or a.max() > np.iinfo(np.uint32).max:
        raise ValueError("indices out of range")
    return np.ascontiguousarray(a, dtype=np.uint32)

def _coords(values, width):
    a = np.asarray(values)
    if a.ndim != 2 or a.shape[1] != width or not len(a):
        raise ValueError(f"expected nonempty (N, {width}) array")
    if a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError("coordinates must be real and finite")
    if np.any(np.abs(a.astype(np.float64)) > np.finfo(np.float32).max):
        raise ValueError("coordinates exceed float32 range")
    return np.ascontiguousarray(a, dtype=np.float32)

def parametrize(positions, indices, normals=None, uvs=None):
    """Return vertex mapping, triangle indices and UV coordinates."""
    a = Atlas()
    a.add_mesh(positions, indices, normals, uvs)
    a.generate()
    return a.get_mesh(0)

class Atlas(_xatlas.Atlas):
    """Reusable atlas; original geometry is never modified."""

    def add_mesh(self, positions, indices, normals=None, uvs=None):
        p = _coords(positions, 3)
        f = _indices(indices, len(p))
        n = None if normals is None else _coords(normals, 3)
        u = None if uvs is None else _coords(uvs, 2)
        return super().add_mesh(p, f, n, u)

    def add_uv_mesh(self, uvs, indices, face_materials=None):
        u = _coords(uvs, 2)
        f = _indices(indices, len(u))
        if face_materials is not None:
            m = np.asarray(face_materials)
            if m.dtype.kind not in "iu" or m.ndim != 1 or len(m) != len(f):
                raise ValueError("face_materials must contain one integer per face")
            if m.min() < 0 or m.max() > np.iinfo(np.uint32).max:
                raise ValueError("face material ID out of range")
            # Upstream checkShape expects a vector with last dimension 1.
            face_materials = np.ascontiguousarray(m.reshape(-1, 1), dtype=np.uint32)
        return super().add_uv_mesh(u, f, face_materials)
