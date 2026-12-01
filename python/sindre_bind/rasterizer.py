"""CPU rasterization for geometry and AI preprocessing; no graphics context."""
from dataclasses import dataclass
import numpy as np
from . import _rasterizer

def _faces(faces):
    f=np.asarray(faces)
    if f.dtype.kind not in "iu" or f.ndim!=2 or f.shape[1]!=3:
        raise ValueError("faces must be an integer (M,3) array")
    return np.require(f,dtype=np.int64,requirements=["C","A"])

@dataclass(frozen=True)
class RasterResult:
    face_id: np.ndarray
    barycentric: np.ndarray
    depth: np.ndarray

    @property
    def mask(self):
        return self.face_id>=0

def rasterize(clip_vertices,faces,width,height,*,threads=0,max_pixels=16777216):
    """Clip-space (N,4) homogeneous vertices, pixel-center NDC convention.
    Row zero is NDC y=-1, face_id=-1 and depth=inf on background.
    Depth is NDC z mapped to [0,1]. Camera-crossing triangles are clipped in homogeneous coordinates;
    barycentrics always refer to the original triangle.
    """
    v=np.asarray(clip_vertices)
    if v.dtype.kind not in "fiu":
        raise TypeError("clip_vertices must be real numeric")
    return RasterResult(*_rasterizer.rasterize(np.require(v,dtype=np.float64,requirements=["C","A"]),_faces(faces),width,height,threads,max_pixels))

def get_visible_faces(result):
    return np.unique(result.face_id[result.mask])

def get_visible_vertices(result,faces):
    return np.unique(_faces(faces)[get_visible_faces(result)])

def interpolate(result,faces,attributes,*,background=0,max_output_bytes=1073741824):
    """Perspective-correct vertex attributes; bounded temporary gathers."""
    f=_faces(faces)
    a=np.asarray(attributes)
    scalar=a.ndim==1
    if scalar: a=a[:,None]
    if a.ndim!=2 or a.shape[1]<=0 or a.dtype.kind not in "fiub":
        raise ValueError("attributes must be real (N,) or (N,C)")
    if f.size and (f.min()<0 or f.max()>=len(a)):
        raise ValueError("face index out of range")
    ids=np.asarray(result.face_id)
    bary=np.asarray(result.barycentric)
    if ids.ndim!=2 or ids.dtype.kind not in "iu" or bary.shape!=ids.shape+(3,):
        raise ValueError("invalid raster result")
    if ids.size and (ids.min() < -1 or ids.max()>=len(f)):
        raise ValueError("raster face ID out of range")
    channels=a.shape[1]
    dtype=np.result_type(a.dtype,np.float32)
    if ids.size*channels*dtype.itemsize>max_output_bytes:
        raise ValueError("interpolated output exceeds byte budget")
    out=np.full((ids.size,channels),background,dtype=dtype)
    ids=ids.ravel()
    weights=bary.reshape(-1,3)
    chunk=max(1,min(65536, 4194304//(3*channels*dtype.itemsize)))
    for start in range(0,ids.size,chunk):
        end=min(start+chunk,ids.size)
        take=np.flatnonzero(ids[start:end]>=0)+start
        if take.size:
            out[take]=np.einsum("pi,pic->pc",weights[take],a[f[ids[take]]],optimize=False)
    out=out.reshape(result.face_id.shape+(channels,))
    return out[...,0] if scalar else out

def render_depth(result): return result.depth
def render_mask(result): return result.mask
def render_face_id(result): return result.face_id
render_attributes=interpolate
render_position=interpolate
render_vertex_color=interpolate

def render_normal(result,faces,normals):
    normals=np.asarray(normals)
    if normals.ndim!=2 or normals.shape[1]!=3:
        raise ValueError("normals must have shape (N,3)")
    n=interpolate(result,faces,normals)
    norm=np.linalg.norm(n,axis=-1,keepdims=True)
    return np.divide(n,norm,out=np.zeros_like(n),where=norm>0)

def render_labels(result,faces,labels,*,background=-1):
    """Nearest barycentric corner, never interpolate discrete IDs."""
    f=_faces(faces)
    labels=np.asarray(labels)
    if labels.ndim!=1 or labels.dtype.kind not in "iub":
        raise ValueError("labels must be a one-dimensional integer array")
    if f.size and (f.min()<0 or f.max()>=len(labels)):
        raise ValueError("face index out of range")
    mask=result.mask
    if labels.dtype.kind=="u" and labels.size and int(labels.max())>np.iinfo(np.int64).max:
        raise ValueError("labels exceed signed int64 range")
    if not isinstance(background,(int,np.integer)):
        raise ValueError("label background must be an integer")
    out=np.full(result.face_id.shape,background,dtype=np.int64)
    fi=result.face_id[mask]
    if fi.size and fi.max()>=len(f):
        raise ValueError("raster face ID out of range")
    corner=np.argmax(result.barycentric[mask],axis=1)
    out[mask]=labels[f[fi,corner]]
    return out

def render_texture(result,uv_faces,uv,texture,*,background=0):
    """Bilinear UV sampling; v=0 at bottom, UV corners may have separate indices."""
    uv=np.asarray(uv)
    texture=np.asarray(texture)
    if uv.ndim!=2 or uv.shape[1]!=2 or not np.isfinite(uv).all() or np.any((uv<0)|(uv>1)):
        raise ValueError("UV must be finite (N,2) in [0,1]")
    if texture.ndim!=3 or min(texture.shape)<=0 or texture.dtype.kind not in "fiu":
        raise ValueError("texture must be nonempty real (H,W,C)")
    coords=interpolate(result,uv_faces,uv)
    h,w,c=texture.shape
    dtype=np.result_type(texture.dtype,np.float32)
    if result.face_id.size*c*dtype.itemsize>1073741824:
        raise ValueError("texture output exceeds byte budget")
    out=np.full(result.face_id.shape+(c,),background,dtype=dtype)
    flat=out.reshape(-1,c); xy=coords.reshape(-1,2); mask=result.mask.ravel()
    chunk=max(1,min(65536,4194304//(4*c*dtype.itemsize)))
    for start in range(0,len(flat),chunk):
        take=np.flatnonzero(mask[start:start+chunk])+start
        if not take.size: continue
        x=np.clip(xy[take,0],0,1)*(w-1); y=(1-np.clip(xy[take,1],0,1))*(h-1)
        x0=np.floor(x).astype(np.intp); y0=np.floor(y).astype(np.intp)
        x1=np.minimum(x0+1,w-1); y1=np.minimum(y0+1,h-1)
        dx=(x-x0)[:,None]; dy=(y-y0)[:,None]
        flat[take]=(1-dy)*((1-dx)*texture[y0,x0]+dx*texture[y0,x1])+dy*((1-dx)*texture[y1,x0]+dx*texture[y1,x1])
    return out
