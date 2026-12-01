"""CPU mesh attributes and UV-corner inpainting (Hunyuan research backend)."""
import numpy as np
from . import _mesh_inpaint as _native

def _indices(a):
    a=np.asarray(a)
    if a.dtype.kind not in "iu":
        raise TypeError("indices must be integers")
    return np.require(a,dtype=np.int64,requirements=["C","A"])

def _mask(a):
    a=np.asarray(a)
    if a.dtype.kind not in "biuf" or (a.dtype.kind=="f" and not np.isfinite(a).all()):
        raise ValueError("mask must be finite real numeric or boolean")
    return np.ascontiguousarray(a!=0,dtype=np.uint8)

def _texture_mask(a):
    return _mask(a)*np.uint8(255)

def _values(a):
    a=np.asarray(a)
    if a.dtype.kind not in "fiub":
        raise TypeError("expected real numeric data")
    return np.require(a,dtype=np.float32,requirements=["C","A"])

def _iterations(method, iterations):
    if method not in ("forward","smooth"):
        raise ValueError("method must be forward or smooth")
    if iterations is None:
        return 0 if method=="forward" else 2
    if not isinstance(iterations,(int,np.integer)) or not 0<=iterations<=1000:
        raise ValueError("iterations must be in [0,1000]")
    return int(iterations)

def inpaint_vertex_attributes(vertices,faces,attributes,known,*,method="forward",iterations=None):
    """Fill unknown rows; return values and status (0 unresolved, 1 known, 2 inferred).
    Known attributes are preserved in float32. Unseeded components remain zero/status 0.
    Do not mutate input buffers concurrently during a call.
    """
    a=_values(attributes)
    scalar=a.ndim==1
    if scalar: a=a[:,None]
    v,m=_native.inpaint(_values(vertices),_indices(faces),a,_mask(known),_iterations(method,iterations))
    return (v[:,0] if scalar else v),m

def inpaint_texture(texture,mask,vertices,uv,faces,uv_faces,*,method="forward",iterations=None):
    """Fill missing UV-corner samples, not arbitrary interior image holes."""
    return _native.from_texture(_values(texture),_texture_mask(mask),_values(vertices),_values(uv),
        _indices(faces),_indices(uv_faces),_iterations(method,iterations),True)

def inpaint_vertex_colors(texture,mask,vertices,uv,faces,uv_faces,*,method="forward",iterations=None):
    """Sample texture into vertex attributes and propagate unknown samples."""
    return _native.from_texture(_values(texture),_texture_mask(mask),_values(vertices),_values(uv),
        _indices(faces),_indices(uv_faces),_iterations(method,iterations),False)

inpaint_features=inpaint_vertex_attributes
propagate_attributes=inpaint_vertex_attributes
