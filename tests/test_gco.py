"""GCO 图割正确性、输入校验及原生资源生命周期测试。"""
import itertools
import numpy as np
import pytest
from sindre_bind.optimization import gco
from sindre_bind.optimization.gco.gco import GCO as Native


def brute_energy(labels, unary, edges, weights, smooth):
    """计算候选标签的原始总能量。
    
    Args:
        labels: 节点标签。
        unary: 一元代价。
        edges: 边数组。
        weights: 边权数组。
        smooth: 平滑代价。
    
    Returns:
        原始目标能量。
    """
    return sum(unary[i,l] for i,l in enumerate(labels)) + sum(w*smooth[labels[a],labels[b]] for (a,b),w in zip(edges,weights))


@pytest.mark.parametrize('dtype', [np.int32,np.int64,np.float32,np.float64])
@pytest.mark.parametrize('algorithm', ['swap','expansion'])
def test_general_graph_matches_bruteforce(dtype, algorithm):
    """验证通用图结果等于穷举最优值。
    
    Args:
        dtype: 代价数据类型。
        algorithm: 待测算法。
    """
    unary = np.array([[2,8],[7,3],[8,2],[6,4]], dtype=dtype)
    edges = np.array([[0,1],[1,2],[2,3]])
    weights = np.array([3,10,1], dtype=dtype)
    smooth = np.array([[0,1],[1,0]],dtype=dtype)
    labels = gco.cut_general_graph(edges,weights,unary,smooth,algorithm=algorithm)
    expected = min(brute_energy(x,unary,edges,weights,smooth) for x in itertools.product(range(2),repeat=4))
    assert brute_energy(labels,unary,edges,weights,smooth) == expected


@pytest.mark.parametrize('shape', [(1,1),(1,4),(4,1),(3,3)])
@pytest.mark.parametrize('connect',[4,8])
def test_grid_and_empty_edges(shape,connect):
    """验证规则网格和空边图。
    
    Args:
        shape: 网格形状。
        connect: 邻域连通数。
    """
    unary=np.zeros((*shape,2),dtype=int); unary[...,0]=5
    labels=gco.cut_grid_graph_simple(unary,np.array([[0,1],[1,0]]),connect=connect)
    assert np.all(labels==1)


@pytest.mark.parametrize('dtype', [np.int32,np.int64,np.float32,np.float64])
def test_native_strides(dtype):
    """验证原生非连续数组。
    
    Args:
        dtype: 代价数据类型。
    """
    base=np.array([[2,8],[7,3],[8,2]],dtype=dtype)
    a=Native(3,2); b=Native(3,2)
    a.set_data_cost(base[::-1]); b.set_data_cost(base[::-1].copy())
    a.set_smooth_cost(np.array([[0,1],[1,0]],dtype=dtype).T)
    b.set_smooth_cost(np.array([[0,1],[1,0]],dtype=dtype))
    a.expansion(); b.expansion()
    assert np.array_equal(a.get_labels(),b.get_labels())
    assert a.compute_energy()==b.compute_energy()


@pytest.mark.parametrize('method,args', [
    ('set_site_data_cost',(-1,0,1)),('set_site_data_cost',(0,-1,1)),
    ('set_neighbor_pair',(-1,1,1)),('get_label_at_site',(-1,)),
    ('init_label_at_site',(-1,0)),('init_label_at_site',(0,-1)),
    ('set_pair_smooth_cost',(-1,0,1)),('expansion_on_alpha',(-1,)),
    ('alpha_beta_swap',(-1,1))])
def test_native_negative_indices(method,args):
    """验证负索引被拒绝。
    
    Args:
        method: 方法名称。
        args: 待调用方法的参数序列。
    """
    with pytest.raises((ValueError,IndexError)): getattr(Native(2,2),method)(*args)


@pytest.mark.parametrize('weights',[np.array([]),np.array([1,2])])
def test_native_weight_lengths(weights):
    """验证边权长度检查。
    
    Args:
        weights: 边权数组。
    """
    with pytest.raises(ValueError): Native(2,2).set_all_neighbors(np.array([0]),np.array([1]),weights)


@pytest.mark.parametrize('bad',[np.nan,np.inf,-np.inf,2**32])
def test_native_bad_cost(bad):
    """验证非法代价检查。
    
    Args:
        bad: 非法输入值。
    """
    with pytest.raises((ValueError,OverflowError)):
        Native(1,2).set_data_cost(np.array([[0,bad]]))


def test_invalid_edges_and_algorithm():
    """验证非法边和算法名。"""
    with pytest.raises(ValueError): Native(2,2).set_all_neighbors(np.array([-1]),np.array([1]),np.array([1]))
    with pytest.raises(ValueError): gco.cut_general_graph(np.empty((0,2),int),np.array([]),np.array([[1,0]]),algorithm='typo')


def test_energy_scale_and_single_costs():
    """验证代价尺度与单项设置。"""
    gc=gco.GCO(); gc.create_general_graph(2,2,True)
    gc.set_data_cost(np.array([[0.25,1.0],[1.0,0.5]]))
    gc.set_neighbor_pair(0,1,0.5); gc.set_smooth_cost(np.array([[0.,1.],[1.,0.]]))
    gc.init_label_at_site(0,0); gc.init_label_at_site(1,1)
    assert gc.compute_data_energy()==pytest.approx(0.75)
    assert gc.compute_smooth_energy()==pytest.approx(0.5)
    assert gc.compute_energy()==pytest.approx(1.25)
    gc.destroy_graph()
    with pytest.raises(RuntimeError): gc.compute_energy()


def test_native_int64_overflow_checked_before_narrowing():
    """验证整数窄化前检查溢出。"""
    with pytest.raises(OverflowError): Native(1,2).set_data_cost(np.array([[0,2**32]],dtype=np.int64))


@pytest.mark.parametrize('order',['edge_first','smooth_first'])
def test_native_product_overflow(order):
    """验证边权和平滑代价乘积溢出检查。
    
    Args:
        order: 设置代价的顺序。
    """
    g=Native(2,2)
    if order=='edge_first':
        g.set_neighbor_pair(0,1,10**9)
        with pytest.raises(OverflowError): g.set_smooth_cost(np.array([[0,10**9],[10**9,0]],dtype=np.int64))
    else:
        g.set_smooth_cost(np.array([[0,10**9],[10**9,0]],dtype=np.int64))
        with pytest.raises(OverflowError): g.set_neighbor_pair(0,1,10**9)


def test_native_duplicate_edge_rejected():
    """验证重复边被拒绝。"""
    g=Native(2,2); g.set_neighbor_pair(0,1,1)
    with pytest.raises(ValueError): g.set_neighbor_pair(0,1,1)


def test_high_level_strided_costs():
    """验证高级入口的非连续代价。"""
    unary=np.array([[2,8],[7,3],[8,2],[6,4]])
    edges=np.array([[0,1],[1,2],[2,3]])
    weights=np.array([3,10,1])
    smooth=np.array([[0,1],[1,0]])
    assert np.array_equal(gco.cut_general_graph(edges,weights,unary,smooth),
                          gco.cut_general_graph(edges,weights,unary[:,::-1][:,::-1],smooth.T))


def test_single_cost_update_preserves_other_bulk_costs():
    """验证单项更新保留其他代价。"""
    gc=gco.GCO(); gc.create_general_graph(2,2)
    gc.set_data_cost(np.array([[2,8],[7,3]]))
    gc.set_site_data_cost(0,0,5)
    gc.init_label_at_site(0,0); gc.init_label_at_site(1,1)
    assert gc.compute_data_energy()==8
    # Create edges before energy finalizes their topology.
    g=gco.GCO(); g.create_general_graph(2,3)
    g.set_data_cost(np.zeros((2,3),int)); g.set_neighbor_pair(0,1,1)
    g.set_smooth_cost(np.array([[0,1,2],[1,0,3],[2,3,0]]))
    g.set_pair_smooth_cost(0,1,4)
    g.init_label_at_site(0,1); g.init_label_at_site(1,2)
    assert g.compute_smooth_energy()==3


def test_native_large_edge_index_not_truncated():
    """验证大索引不被静默截断。"""
    with pytest.raises(ValueError):
        Native(2,2).set_all_neighbors(np.array([2**32],np.int64),np.array([1],np.int64),np.array([1]))


@pytest.mark.parametrize('algorithm',['expansion','swap'])
def test_large_terminal_accumulation(algorithm):
    """验证终端容量累计不溢出。
    
    Args:
        algorithm: 待测算法。
    """
    # Four expensive edges incident on one vertex overflow an int32 residual.
    unary=np.array([[0,1000000000]]+[[1000000000,0]]*4,dtype=np.int64)
    edges=np.array([[0,i] for i in range(1,5)])
    weights=np.full(4,900000000,dtype=np.int64)
    smooth=np.array([[0,1],[1,0]],dtype=np.int64)
    labels=gco.cut_general_graph(edges,weights,unary,smooth,algorithm=algorithm)
    expected=min(brute_energy(x,unary,edges,weights,smooth) for x in itertools.product(range(2),repeat=5))
    assert brute_energy(labels,unary,edges,weights,smooth)==expected


def test_cost_table_index_overflow():
    """验证代价表索引预算。"""
    with pytest.raises(OverflowError):
        Native(100000,100000)


@pytest.mark.parametrize('algorithm',['expansion','swap'])
def test_callback_reentrant_mutation_is_rejected(algorithm):
    """验证回调重入修改被拒绝。
    
    Args:
        algorithm: 待测算法。
    """
    import subprocess,sys
    code = '''
"""隔离验证 GCO 回调期间禁止重入修改。"""
import numpy as np
from sindre_bind.optimization.gco.gco import GCO
g=GCO(3,2)
g.set_data_cost(np.array([[3,0],[0,3],[3,0]]))
g.set_neighbor_pair(0,1,1)
g.set_neighbor_pair(1,2,1)
def callback(*args):
    """模拟在平滑代价回调期间修改原生图。

    Args:
        *args: 节点与标签索引。

    Returns:
        两个标签是否不同对应的整数代价。
    """
    g.set_site_data_cost(0,0,9)
    return int(args[2]!=args[3])
g.set_smooth_cost_function(callback)
try:
    getattr(g,sys.argv[1])()
except (RuntimeError,ValueError):
    pass
else:
    raise AssertionError("recursive mutation accepted")
g.set_smooth_cost(np.array([[0,1],[1,0]]))
getattr(g,sys.argv[1])()
assert np.all((g.get_labels()>=0)&(g.get_labels()<2))
'''.replace('import numpy as np','import sys\nimport numpy as np',1)
    r=subprocess.run([sys.executable,'-c',code,algorithm],capture_output=True,text=True,timeout=20)
    assert r.returncode==0,r.stderr


def test_repeated_graph_lifetime():
    """反复创建并释放图对象。"""
    u=np.array([[3,0],[0,3],[3,0]],dtype=np.int32)
    e=np.array([[0,1],[1,2]])
    w=np.ones(2,dtype=np.int32)
    p=np.array([[0,1],[1,0]],dtype=np.int32)
    for _ in range(200):
        labels=gco.cut_general_graph(e,w,u,p)
        assert labels.tolist()==[1,0,1]
