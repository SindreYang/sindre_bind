"""Research-only 3D narrow-band graph cut, source=1 and sink=0."""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from . import _touch_expand

@dataclass(frozen=True)
class TouchExpandResult:
    labels: np.ndarray
    energy: int
    elapsed_time: float
    active_nodes: int
    method: str = 'touch_expand'

def solve(tlinks, smoothness=1, *, initial=None, neighborhood=6, dilation_step=2, full=False):
    """Signed int16 terminal costs (positive favors 1), 3D (z,y,x).
    Initial is a binary coarse or full-resolution volume; defaults to unary signs.
    Full=True activates every node for a conventional full-graph comparison.
    """
    t=np.asarray(tlinks)
    if t.ndim!=3 or not t.size or t.dtype.kind not in 'iu' or np.any(t<-32768) or np.any(t>32767):
        raise ValueError("tlinks must be a nonempty 3D signed-int16-range integer volume")
    t=np.ascontiguousarray(t,dtype=np.int16)
    s=np.asarray(t>0 if initial is None else initial)
    if s.ndim!=3 or not s.size or np.any((s!=0)&(s!=1)):
        raise ValueError("initial must be a binary 3D volume")
    if not isinstance(neighborhood,(int,np.integer)) or not isinstance(dilation_step,(int,np.integer)):
        raise ValueError("neighborhood and dilation_step must be integers")
    start=perf_counter()
    labels,energy,active=_touch_expand.solve(t,np.ascontiguousarray(s,dtype=np.uint8),float(smoothness),int(neighborhood),int(dilation_step),bool(full))
    return TouchExpandResult(labels,int(energy),perf_counter()-start,int(active))

__all__=['solve','TouchExpandResult']
