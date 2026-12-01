"""规则网格最大流正确性及跨块跨页测试。"""
import itertools
import numpy as np
import pytest
pytest.importorskip('sindre_bind.optimization.region_push_relabel._region_push_relabel', exc_type=ImportError)
from sindre_bind.optimization import region_push_relabel

@pytest.mark.parametrize('shape',[(2,3),(2,2,2)])
def test_grid_exact(shape):
    """验证规则网格割能量与穷举一致。
    
    Args:
        shape: 网格形状。
    """
    rng=np.random.default_rng(7)
    source=rng.integers(0,5,size=shape);sink=rng.integers(0,5,size=shape)
    weights=[rng.integers(0,4,size=tuple(s-(j==a) for j,s in enumerate(shape))) for a in range(len(shape))]
    rev=[rng.integers(0,4,size=w.shape) for w in weights]
    def energy(x):
        """计算候选标签的有向割能量。
        
        Args:
            x: 候选标签。
        
        Returns:
            原始目标能量。
        """
        result=np.where(x,source,sink).sum()
        for axis,(f,b) in enumerate(zip(weights,rev)):
            l=np.take(x,range(shape[axis]-1),axis=axis)
            r=np.take(x,range(1,shape[axis]),axis=axis)
            result+=f[(l==0)&(r==1)].sum()+b[(l==1)&(r==0)].sum()
        return result
    optimum=min(energy(np.array(x).reshape(shape)) for x in itertools.product(range(2),repeat=source.size))
    r=region_push_relabel.solve(source,sink,weights,rev)
    assert r.energy==energy(r.labels)==optimum
    assert r.labels.shape==shape

def test_multiple_blocks():
    """验证多块规则网格。"""
    source=np.zeros((9,11),int);sink=np.ones_like(source)*3
    weights=[np.ones((8,11),int),np.ones((9,10),int)]
    r=region_push_relabel.solve(source,sink,weights)
    assert r.energy==0
    assert np.all(r.labels==1)


@pytest.mark.parametrize('shape',[(9,9,9),(2,9,17),(17,2,9)])
def test_multiblock_3d_boundary_masks(shape):
    """验证三维跨块边界掩码。
    
    Args:
        shape: 网格形状。
    """
    rng=np.random.default_rng(19)
    target=rng.integers(0,2,size=shape,dtype=np.int64)
    source=(1-target)*30; sink=target*30
    weights=[np.ones(tuple(s-(j==a) for j,s in enumerate(shape)),dtype=np.int64) for a in range(3)]
    r=region_push_relabel.solve(source,sink,weights)
    assert np.array_equal(r.labels,target)
    assert r.energy==sum(np.count_nonzero(np.diff(target,axis=a)) for a in range(3))


@pytest.mark.parametrize('shape',[(13,17),(9,9,9),(25,25,25)])
def test_directed_grid_matches_qpbo_across_pages(shape):
    """用 QPBO 精确次模下界验证跨页有向网格。
    
    Args:
        shape: 网格形状。
    """
    from sindre_bind.optimization import qpbo
    rng=np.random.default_rng(20261202)
    source=rng.integers(0,12,size=shape,dtype=np.int64)
    sink=rng.integers(0,12,size=shape,dtype=np.int64)
    node_ids=np.arange(source.size,dtype=np.int64).reshape(shape)
    forward=[];reverse=[];edges=[];potentials=[]
    for axis in range(len(shape)):
        lo=np.take(node_ids,range(shape[axis]-1),axis=axis)
        hi=np.take(node_ids,range(1,shape[axis]),axis=axis)
        fw=rng.integers(0,8,size=lo.shape,dtype=np.int64)
        bw=rng.integers(0,8,size=lo.shape,dtype=np.int64)
        forward.append(fw);reverse.append(bw)
        edges.append(np.column_stack((lo.ravel(),hi.ravel())))
        p=np.zeros((lo.size,2,2),dtype=np.float64)
        p[:,0,1]=fw.ravel();p[:,1,0]=bw.ravel()
        potentials.append(p)
    unary=np.column_stack((sink.ravel(),source.ravel()))
    es=np.concatenate(edges);p=np.concatenate(potentials)
    reference=qpbo.solve(unary,es,pairwise_cost=p)
    result=region_push_relabel.solve(source,sink,forward,reverse)
    # Submodular pairwise energy: the QPBO roof-dual bound is exact.
    assert reference.complete
    assert reference.energy==pytest.approx(reference.lower_bound,abs=1e-7)
    assert result.energy==pytest.approx(reference.energy,abs=1e-7)
    labels=result.labels.ravel()
    actual=unary[np.arange(labels.size),labels].sum()+p[np.arange(len(es)),labels[es[:,0]],labels[es[:,1]]].sum()
    assert actual==result.energy
