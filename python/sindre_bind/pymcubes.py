"""CPU PyMCubes isosurface extraction, in array-axis order."""
import numpy as np
from ._pymcubes import marching_cubes as _marching_cubes
from ._pymcubes_smoothing import smooth, smooth_gaussian, smooth_constrained, signed_distance_function

__all__ = ["marching_cubes", "sdf_to_mesh", "tsdf_to_mesh", "voxel_to_mesh",
           "occupancy_to_mesh", "volume_to_mesh", "marching_cubes_func", "labels_to_mesh", "smooth", "smooth_gaussian",
           "smooth_constrained", "signed_distance_function"]

def marching_cubes(volume, level=0.0, *, spacing=(1., 1., 1.), origin=(0., 0., 0.)):
    """Return independent (V,3) float64 vertices and (F,3) int64 faces.
    Coordinates follow NumPy axis order. No topology repair is performed.
    Do not mutate inputs concurrently during the initial snapshot.
    """
    spacing = np.asarray(spacing, dtype=np.float64)
    origin = np.asarray(origin, dtype=np.float64)
    if (spacing.shape != (3,) or origin.shape != (3,) or
            not np.isfinite(spacing).all() or not np.isfinite(origin).all() or
            np.any(spacing <= 0)):
        raise ValueError("spacing must be positive and finite; origin must be finite (3,)")
    v, f = _marching_cubes(np.require(np.asarray(volume),requirements=["A"]), level)
    with np.errstate(over="raise", invalid="raise"):
        v *= spacing
        v += origin
    return v, f

def sdf_to_mesh(sdf, level=0.0, **kwargs):
    return marching_cubes(sdf, level, **kwargs)

tsdf_to_mesh = sdf_to_mesh
volume_to_mesh = marching_cubes

def voxel_to_mesh(voxels, **kwargs):
    """Extract the 0.5 contour of a binary occupancy volume."""
    voxels = np.asarray(voxels)
    if voxels.dtype.kind not in "biuf" or (voxels.dtype.kind=="f" and not np.isfinite(voxels).all()):
        raise ValueError("voxels must be finite real numeric or boolean")
    return marching_cubes(voxels.astype(bool,copy=False), 0.5, **kwargs)

def occupancy_to_mesh(occupancy, level=0.5, **kwargs):
    return marching_cubes(occupancy, level, **kwargs)

def labels_to_mesh(labels, values=None, **kwargs):
    """Extract each requested non-background integer label independently."""
    labels = np.asarray(labels)
    if labels.dtype.kind not in "iub" or labels.ndim != 3:
        raise ValueError("labels must be a 3D integer array")
    if values is None:
        values = np.unique(labels)
        values = values[values != 0]
    values = np.asarray(values)
    if values.ndim != 1 or (values.size and values.dtype.kind not in "iub"):
        raise ValueError("values must be a one-dimensional integer array")
    return {int(label): voxel_to_mesh(labels == label, **kwargs) for label in values}

def marching_cubes_func(lower, upper, shape, function, level=0.0):
    """Sample a vectorized NumPy function on a regular grid, then extract."""
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    if lower.shape != (3,) or upper.shape != (3,) or not np.isfinite([lower, upper]).all() or np.any(upper <= lower):
        raise ValueError("bounds must be finite, strictly increasing (3,) vectors")
    shape = tuple(shape)
    if len(shape) != 3 or any(not isinstance(n, (int, np.integer)) or n < 2 for n in shape):
        raise ValueError("shape must contain three integer dimensions >= 2")
    axes = [np.linspace(a, b, n) for a, b, n in zip(lower, upper, shape)]
    x, y, z = np.meshgrid(*axes, indexing="ij", sparse=True)
    volume = np.broadcast_to(function(x, y, z), shape)
    return marching_cubes(volume, level, spacing=(upper-lower)/(np.asarray(shape)-1), origin=lower)
