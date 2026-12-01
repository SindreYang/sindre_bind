import itertools
import numpy as np
import pytest
from sindre_bind.optimization import srmp, GraphCut

def test_higher_order():
    u=np.array([[1.,0.],[1.,0.],[1.,0.]])
    table=np.full((2,2,2),7.);table[1,1,1]=0
    r=srmp.solve(u,[([2,0,1],table)])
    assert r.labels.tolist()==[1,1,1]
    assert r.energy==pytest.approx(0)
    assert r.lower_bound==pytest.approx(0,abs=1e-8)

def test_pairwise_bound():
    u=np.array([[1.,0.],[0.,2.],[0.3,0.]])
    e=np.array([[0,1],[1,2],[2,0]])
    w=np.array([0.8,1.,0.4]);p=np.array([[0.,2.],[-1.,0.]])
    r=GraphCut(u,e,w,p).solve(method='srmp')
    exact=min(sum(u[i,x[i]] for i in range(3))+sum(w[j]*p[x[a],x[b]] for j,(a,b) in enumerate(e)) for x in itertools.product(range(2),repeat=3))
    assert r.lower_bound<=exact+1e-7<=r.energy+2e-7

def test_validation_and_unary():
    assert srmp.solve([[1.,0.],[0.,2.]]).labels.tolist()==[1,0]
    with pytest.raises(ValueError):srmp.solve(np.zeros((2,2)),[([0,0],np.zeros((2,2)))])


@pytest.mark.parametrize('seed',range(8))
def test_disconnected_higher_order_factors(seed):
    rng=np.random.default_rng(seed)
    u=rng.normal(size=(7,2))
    factors=[([2,0,1],rng.normal(size=(2,2,2))),([5,3,4],rng.normal(size=(2,2,2)))]
    def energy(x):
        return sum(u[i,x[i]] for i in range(7))+sum(c[tuple(x[i] for i in scope)] for scope,c in factors)
    optimum=min(energy(x) for x in itertools.product(range(2),repeat=7))
    r=srmp.solve(u,factors,max_iterations=200)
    assert r.energy==pytest.approx(energy(r.labels))
    assert r.energy==pytest.approx(optimum,abs=1e-7)
    assert r.lower_bound==pytest.approx(optimum,abs=1e-7)
