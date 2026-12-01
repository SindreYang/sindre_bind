"""SRMP 高阶因子、批量成对接口和下界测试。"""
import itertools
import numpy as np
import pytest
from sindre_bind.optimization import srmp, GraphCut

def test_higher_order():
    """验证高阶因子标签轴顺序。"""
    u=np.array([[1.,0.],[1.,0.],[1.,0.]])
    table=np.full((2,2,2),7.);table[1,1,1]=0
    r=srmp.solve(u,[([2,0,1],table)])
    assert r.labels.tolist()==[1,1,1]
    assert r.energy==pytest.approx(0)
    assert r.lower_bound==pytest.approx(0,abs=1e-8)

def test_pairwise_bound():
    """验证成对能量和下界。"""
    u=np.array([[1.,0.],[0.,2.],[0.3,0.]])
    e=np.array([[0,1],[1,2],[2,0]])
    w=np.array([0.8,1.,0.4]);p=np.array([[0.,2.],[-1.,0.]])
    r=GraphCut(u,e,w,p).solve(method='srmp')
    exact=min(sum(u[i,x[i]] for i in range(3))+sum(w[j]*p[x[a],x[b]] for j,(a,b) in enumerate(e)) for x in itertools.product(range(2),repeat=3))
    assert r.lower_bound<=exact+1e-7<=r.energy+2e-7

def test_validation_and_unary():
    """验证纯一元问题及非法因子。"""
    assert srmp.solve([[1.,0.],[0.,2.]]).labels.tolist()==[1,0]
    with pytest.raises(ValueError):srmp.solve(np.zeros((2,2)),[([0,0],np.zeros((2,2)))])


@pytest.mark.parametrize('seed',range(8))
def test_disconnected_higher_order_factors(seed):
    """验证不连通高阶因子的能量和下界。
    
    Args:
        seed: 随机种子。
    """
    rng=np.random.default_rng(seed)
    u=rng.normal(size=(7,2))
    factors=[([2,0,1],rng.normal(size=(2,2,2))),([5,3,4],rng.normal(size=(2,2,2)))]
    def energy(x):
        """计算指定标签的原始高阶能量。
        
        Args:
            x: 候选标签。
        
        Returns:
            原始目标能量。
        """
        return sum(u[i,x[i]] for i in range(7))+sum(c[tuple(x[i] for i in scope)] for scope,c in factors)
    optimum=min(energy(x) for x in itertools.product(range(2),repeat=7))
    r=srmp.solve(u,factors,max_iterations=200)
    assert r.energy==pytest.approx(energy(r.labels))
    assert r.energy==pytest.approx(optimum,abs=1e-7)
    assert r.lower_bound==pytest.approx(optimum,abs=1e-7)


@pytest.mark.parametrize('seed',range(8))
def test_batch_pairwise_matches_general_factors(seed):
    """验证批量成对入口与通用因子入口一致。
    
    Args:
        seed: 随机种子。
    """
    rng=np.random.default_rng(seed)
    u=rng.normal(size=(9,3))
    edges=np.column_stack((np.arange(8),np.arange(1,9)))
    edges[::2]=edges[::2,::-1]
    weights=rng.uniform(-1,2,size=8)
    p=rng.normal(size=(3,3))
    u_before=u.copy(); e_before=edges.copy(); p_before=p.copy()
    a=srmp.solve_pairwise(u,edges,weights,p)
    b=srmp.solve(u,[(edge,w*p) for edge,w in zip(edges,weights)])
    assert np.array_equal(a.labels,b.labels)
    assert a.energy==pytest.approx(b.energy,abs=1e-8)
    assert a.lower_bound==pytest.approx(b.lower_bound,abs=1e-8)
    assert np.array_equal(u,u_before) and np.array_equal(edges,e_before) and np.array_equal(p,p_before)


def test_batch_pairwise_empty_and_invalid_indices():
    """验证空边和非法索引。"""
    r=srmp.solve_pairwise([[1.,0.],[0.,2.]],np.empty((0,2),int),np.empty(0))
    assert r.labels.tolist()==[1,0]
    for e in [[[0,0]],[[0,2]],[[0,2**32]]]:
        with pytest.raises(ValueError):
            srmp.solve_pairwise([[1.,0.],[0.,2.]],e,[1.])
    with pytest.raises(ValueError):
        srmp.solve_pairwise([[1.,0.],[0.,2.]],[[0,1]],[np.inf])
