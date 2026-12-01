"""研究用三维窄带图割，源标签为 1，汇标签为 0。"""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from . import _touch_expand

@dataclass(frozen=True)
class TouchExpandResult:
    """保存窄带图割结果。
    
    Attributes:
        labels: 三维标签数组。
        energy: 割能量。
        elapsed_time: 耗时，秒。
        active_nodes: 活跃节点数。
        method: 求解器名称。
    """
    labels: np.ndarray
    energy: int
    elapsed_time: float
    active_nodes: int
    method: str = 'touch_expand'

def solve(tlinks, smoothness=1, *, initial=None, neighborhood=6, dilation_step=2, full=False):
    """求解三维窄带或完整网格图割。
    
    Args:
        tlinks: (z, y, x) 有符号 int16 范围端点代价，正值倾向标签 1。
        smoothness: 平滑代价。
        initial: 可选粗分辨率或完整分辨率二值体素，默认按一元代价符号。
        neighborhood: 邻域类型。
        dilation_step: 窄带扩张步长。
        full: 是否激活所有节点。
    
    Returns:
        TouchExpandResult。
    
    Raises:
        ValueError: 数组、索引或参数不符合要求时。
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
