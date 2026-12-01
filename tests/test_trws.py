"""TRW-S 树图、环图及输入验证测试。"""
import itertools
import numpy as np
import pytest
from sindre_bind.optimization import GraphCut, trws


def energy(x,u,e,w,s):
    """计算候选标签的原始成对能量。
    
    Args:
        x: 候选标签。
        u: 一元代价。
        e: 边数组。
        w: 边权。
        s: 平滑代价。
    
    Returns:
        原始目标能量。
    """
    return sum(u[i,l] for i,l in enumerate(x)) + sum(v*s[x[a],x[b]] for (a,b),v in zip(e,w))


@pytest.mark.parametrize('k',[2,3,5])
@pytest.mark.parametrize('potts',[True,False])
def test_tree_matches_exhaustive(k,potts):
    """验证树图求解与穷举最优值一致。
    
    Args:
        k: 标签数量。
        potts: 是否使用 Potts 代价。
    """
    rng=np.random.default_rng(7+k)
    u=rng.normal(size=(4,k))
    e=np.array([[0,1],[1,2],[1,3]])
    w=np.array([.6,1.2,2.])
    s=np.ones((k,k))-np.eye(k) if potts else rng.normal(size=(k,k))
    r=trws.solve(u,e,w,s,max_iterations=200)
    optimum=min(energy(x,u,e,w,s) for x in itertools.product(range(k),repeat=4))
    assert energy(r.labels,u,e,w,s)==pytest.approx(r.energy)
    assert r.energy==pytest.approx(optimum)
    assert r.lower_bound==pytest.approx(optimum)
    assert 1<=r.iterations<=200


def test_loop_bound_and_unified_interface():
    """验证环图下界及统一接口。"""
    rng=np.random.default_rng(42)
    u=rng.normal(size=(5,3)); e=np.array([[0,1],[1,2],[2,3],[3,4],[0,4]])
    w=np.array([1.,-2.,1.,2.,1.]); s=rng.normal(size=(3,3))
    r=GraphCut(u,e,w,s).solve(method='trws',n_iter=100)
    optimum=min(energy(x,u,e,w,s) for x in itertools.product(range(3),repeat=5))
    assert r.method=='trws'
    assert r.lower_bound <= optimum+1e-8 <= r.energy+2e-8
    assert r.energy==pytest.approx(energy(r.labels,u,e,w,s))
    assert r.converged is None


def test_no_edges_and_isolated_nodes():
    """验证孤立节点的独立最优标签。"""
    u=np.array([[5.,0.],[2.,3.],[3.,1.]])
    r=trws.solve(u,np.empty((0,2),int),np.empty(0))
    assert r.labels.tolist()==[1,0,1]
    assert r.energy==pytest.approx(3.)
    assert r.lower_bound==pytest.approx(3.)


@pytest.mark.parametrize('edges', [np.array([[0.,1.]]),np.array([[1,0]]),np.array([[0,3]]),np.array([[0,0]])])
def test_invalid_edges(edges):
    """验证非法边被拒绝。
    
    Args:
        edges: 非法边数组。
    """
    with pytest.raises(ValueError):
        trws.solve(np.zeros((3,2)),edges,np.ones(1))


def test_bad_cost_and_options():
    """验证非法代价与迭代选项。"""
    with pytest.raises(ValueError):
        trws.solve([[0,np.inf]],np.empty((0,2),int),[])
    with pytest.raises(ValueError):
        trws.solve([[0,1]],np.empty((0,2),int),[],max_iterations=0)
    with pytest.raises(ValueError):
        GraphCut([[0,1]],np.empty((0,2),int),[]).solve(method='trws',algorithm='swap')
