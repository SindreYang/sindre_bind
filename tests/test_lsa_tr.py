import itertools
import numpy as np
import pytest
from sindre_bind.optimization import lsa_tr, GraphCut

def test_submodular_exact():
    u=np.array([[1.,0.],[0.,4.],[4.,0.]])
    e=np.array([[0,1],[1,2]])
    w=np.array([.5,2.])
    r=GraphCut(u,e,w).solve(method='lsa_tr')
    opt=min(sum(u[i,x[i]] for i in range(3))+sum(w[j]*(x[a]!=x[b]) for j,(a,b) in enumerate(e)) for x in itertools.product(range(2),repeat=3))
    assert r.energy==pytest.approx(opt)
    assert r.lower_bound is None

@pytest.mark.parametrize('seed',range(5))
def test_signed_pairwise_monotone(seed):
    rng=np.random.default_rng(seed)
    u=rng.normal(size=(4,2));e=np.array([[0,1],[0,2],[1,2],[2,3]])
    p=rng.normal(size=(4,2,2))
    init=np.array([1,1,1,1])
    def energy(x):
        return u[np.arange(4),x].sum()+p[np.arange(4),x[e[:,0]],x[e[:,1]]].sum()
    r=lsa_tr.solve(u,e,pairwise_cost=p,init_labels=init,max_iterations=100)
    assert set(r.labels)<={0,1}
    assert r.energy==pytest.approx(energy(r.labels))
    assert r.energy<=energy(init)+1e-8
    assert 1<=r.iterations<=100

def test_empty_graph_and_invalid_init():
    u=np.array([[2.,0.],[0.,1.]])
    e=np.empty((0,2),int)
    r=lsa_tr.solve(u,e,init_labels=[0,1])
    assert r.labels.tolist()==[1,0]
    with pytest.raises(ValueError):lsa_tr.solve(u,e,init_labels=[-1,1])
