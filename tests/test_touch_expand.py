"""TouchExpand 三维窄带及完整图割正确性测试。"""
import itertools
import numpy as np
import pytest
from sindre_bind.optimization import touch_expand

@pytest.mark.parametrize('full',[True,False])
def test_small_exact(full):
    """验证小体素图与穷举最优值一致。
    
    Args:
        full: 是否使用完整网格。
    """
    t=np.array([[[-9,8],[-6,9]],[[-8,10],[-7,9]]],dtype=np.int16)
    def cost(x):
        """计算候选标签的原始割能量。
        
        Args:
            x: 候选标签。
        
        Returns:
            原始目标能量。
        """
        x=np.array(x).reshape(t.shape)
        value=np.where(x,np.maximum(-t,0),np.maximum(t,0)).sum()
        return value+sum(np.count_nonzero(np.diff(x,axis=a))*2 for a in range(3))
    r=touch_expand.solve(t,2,full=full)
    assert r.energy==min(cost(x) for x in itertools.product([0,1],repeat=t.size))
    assert r.energy==cost(r.labels)
    assert 0<=r.active_nodes<=t.size

def test_seed_and_validation():
    """验证粗分辨率种子和输入校验。"""
    t=np.full((4,4,4),20,np.int16)
    r=touch_expand.solve(t,1,initial=np.ones((2,2,2),np.uint8))
    assert r.energy==0 and np.all(r.labels==1)
    with pytest.raises(ValueError):touch_expand.solve(np.ones((2,2,2))*0.5)
