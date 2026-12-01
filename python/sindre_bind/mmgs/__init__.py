"""Feature-aware triangular surface remeshing, with NumPy arrays."""
import numpy as np
from . import _mmgs


def _ids(value, shape):
    if value is None:
        return np.empty(shape, dtype=np.int64)
    a = np.asarray(value)
    if a.size == 0:
        return np.empty(shape, dtype=np.int64)
    if a.dtype.kind not in "iu" or (a.dtype.kind == "u" and np.any(a > np.iinfo(np.int64).max)):
        raise ValueError("Indices must be integers in int64 range")
    return np.ascontiguousarray(a, dtype=np.int64)


def _real(value):
    a = np.asarray(value)
    if a.dtype.kind not in "iuf":
        raise ValueError("Expected real numeric array")
    return np.ascontiguousarray(a, dtype=np.float64)


def remesh(vertices, faces, *, hmin=None, hmax=None, hausd=None, hgrad=None,
           hsiz=None, feature_angle=30.0, anisotropic=False, metric=None,
           fixed_vertices=None, feature_edges=None, required_edges=None,
           memory_mb=512, noinsert=False, noswap=False, nomove=False):
    """Return new vertices and triangular faces using MMGS only.

    Lengths and hausd use input model units. feature_angle is in degrees;
    None disables automatic angle detection. feature_edges are marked ridges;
    required_edges and fixed_vertices constrain original entities.
    metric is (N,) local sizes or (N,6) positive definite tensors in MMG
    order (m11,m12,m13,m22,m23,m33); do not combine it with hsiz.
    Indices are zero-based. MMGS may change topology and indexing; it is
    not a self-intersection repair algorithm. Native work is serialized.
    """
    if not isinstance(memory_mb,(int,np.integer)) or isinstance(memory_mb,(bool,np.bool_)):
        raise ValueError("memory_mb must be an integer")
    options = {"mem":int(memory_mb),"angle":int(feature_angle is not None),
               "anisosize":int(bool(anisotropic)),"noinsert":int(bool(noinsert)),
               "noswap":int(bool(noswap)),"nomove":int(bool(nomove))}
    for key,value in (("hmin",hmin),("hmax",hmax),("hausd",hausd),("hgrad",hgrad),
                      ("hsiz",hsiz),("ar",feature_angle)):
        if value is not None:
            options[key]=float(value)
    return _mmgs.remesh(_real(vertices),_ids(faces,(0,3)),_ids(fixed_vertices,(0,)),
                       _ids(feature_edges,(0,2)),_ids(required_edges,(0,2)),
                       np.empty(0,dtype=np.float64) if metric is None else _real(metric),options)


__all__=["remesh"]
