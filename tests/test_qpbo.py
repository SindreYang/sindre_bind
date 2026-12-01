import itertools
import numpy as np
import pytest
from sindre_bind.optimization import qpbo, GraphCut

def test_submodular_exact():
    u=np.array([[0.,4.],[4.,0.],[3.,0.]])
    e=np.array([[0,1],[1,2]])
    w=np.array([1.,2.])
    r=GraphCut(u,e,w).solve(method='qpbo')
    opt=min(sum(u[i,x[i]] for i in range(3))+sum(w[j]*(x[a]!=x[b]) for j,(a,b) in enumerate(e)) for x in itertools.product(range(2),repeat=3))
    assert r.complete
    assert r.energy==pytest.approx(opt)
    assert r.lower_bound==pytest.approx(opt)

def test_frustrated_triangle_partial():
    r=qpbo.solve(np.zeros((3,2)),np.array([[0,1],[0,2],[1,2]]),np.ones(3),np.eye(2),weak=False)
    assert set(r.labels)<= {-1,0,1}
    assert not r.complete
    assert r.energy is None
    assert r.lower_bound<=1+1e-8

def test_per_edge_and_isolated():
    u=np.array([[1.,0.],[0.,1.],[2.,0.]])
    r=qpbo.solve(u,np.array([[0,1]]),pairwise_cost=np.array([[[0.,4.],[0.,0.]]]))
    assert r.complete and r.labels.tolist()==[1,0,1]
    assert r.energy==pytest.approx(0.)
    assert qpbo.solve(u,np.empty((0,2),int)).labels.tolist()==[1,0,1]

@pytest.mark.parametrize('edges',[np.array([[0.,1.]]),np.array([[0,3]]),np.array([[0,0]]),np.array([[0,1],[0,1]])])
def test_invalid_edges(edges):
    with pytest.raises(ValueError):qpbo.solve(np.zeros((3,2)),edges)
