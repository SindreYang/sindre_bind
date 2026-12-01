"""图割优化接口，统一 NumPy 输入验证及代价尺度。"""
import numpy as np
from .gco import GCO as _GCOCore

_UNARY_FLOAT_PRECISION = 100000
_PAIRWISE_FLOAT_PRECISION = 1000
_SMOOTH_COST_PRECISION = 100
_MAX_COST = 1000000000


class PyGcoError(ValueError):
    """GCO Python 输入错误基类。
    """
    pass


class ShapeMismatchError(PyGcoError):
    """输入数组形状不匹配错误。
    """
    pass


class DataTypeNotSupportedError(PyGcoError):
    """不支持的数据类型或非有限代价错误。
    """
    pass


class IndexOutOfBoundError(PyGcoError):
    """节点、标签或边索引越界错误。
    """
    pass


def _numeric(value, name):
    """验证有符号整数或浮点代价。
    
    Args:
        value: 输入值。
        name: 参数名。
    
    Returns:
        NumPy 数组。
    
    Raises:
        DataTypeNotSupportedError: 类型不支持或包含非有限值时。
    """
    a = np.asarray(value)
    if a.dtype.kind not in 'if' or not np.isfinite(a).all():
        raise DataTypeNotSupportedError(f'{name} must contain finite signed integers or floats')
    return a


def _index(value, size, name):
    """校验零基索引。
    
    Args:
        value: 整数索引。
        size: 索引上界，不包含。
        name: 参数名。
    
    Returns:
        Python 整数。
    
    Raises:
        IndexOutOfBoundError: 非整数或越界时。
    """
    if not isinstance(value, (int, np.integer)) or not 0 <= value < size:
        raise IndexOutOfBoundError(f'{name} must be an integer in [0, {size})')
    return int(value)


class GCO:
    """构建图并设置代价，使用图割优化标签。
    
    Attributes:
        handle: 原生对象标识，未创建时 None。
        nb_sites: 节点数量。
        nb_labels: 标签数量。
        energy_is_float: 是否使用浮点代价定点缩放。
    
    Notes:
        可调用 destroy_graph 主动释放原生资源。
    """
    def __init__(self):
        """初始化未创建图的求解器。
        """
        self._gc = None
        self.handle = None
        self.nb_sites = self.nb_labels = 0
        self.energy_is_float = False

    def create_general_graph(self, num_sites, num_labels, energy_is_float=False):
        """创建指定规模的原生图。
        
        Args:
            num_sites: 正整数节点数。
            num_labels: 至少两个标签。
            energy_is_float: 是否启用浮点定点缩放。
        
        Raises:
            ValueError: 数组、索引或参数不符合要求时。
        """
        for value, minimum, name in ((num_sites, 1, 'num_sites'), (num_labels, 2, 'num_labels')):
            if not isinstance(value, (int, np.integer)) or not minimum <= value <= np.iinfo(np.int32).max:
                raise ValueError(f'{name} must be an integer >= {minimum} within int32 range')
        self._gc = _GCOCore(int(num_sites), int(num_labels))
        self.nb_sites, self.nb_labels = int(num_sites), int(num_labels)
        self.energy_is_float = bool(energy_is_float)
        self.handle = id(self._gc)

    def destroy_graph(self):
        """释放当前图并重置节点及标签数量。
        """
        self._gc = None
        self.handle = None
        self.nb_sites = self.nb_labels = 0

    def _core(self):
        """取得已创建的原生图对象。
        
        Returns:
            原生 GCO 对象。
        
        Raises:
            RuntimeError: 尚未创建或已释放时。
        """
        if self._gc is None:
            raise RuntimeError('Graph has not been created or has been destroyed')
        return self._gc

    def _convert(self, value, scale, name):
        """按当前代价模式量化并检查安全范围。
        
        Args:
            value: 代价数据。
            scale: 浮点模式缩放系数。
            name: 参数名。
        
        Returns:
            连续 int32 数组。
        
        Raises:
            ValueError: 整数模式含小数时。
            OverflowError: 缩放后超出安全范围时。
        """
        a = _numeric(value, name)
        if not self.energy_is_float and a.dtype.kind == 'f' and (a != np.trunc(a)).any():
            raise ValueError('Fractional costs require energy_is_float=True')
        scaled = a.astype(np.float64) * (scale if self.energy_is_float else 1)
        if not np.isfinite(scaled).all() or (np.abs(scaled) > _MAX_COST).any():
            raise OverflowError(f'{name} exceeds supported range after scaling')
        return np.ascontiguousarray(np.rint(scaled), dtype=np.int32)

    def _back(self, energy):
        """将原生能量转换回调用方代价尺度。
        
        Args:
            energy: 原生整数能量。
        
        Returns:
            恢复尺度的能量。
        """
        return energy / _UNARY_FLOAT_PRECISION if self.energy_is_float else energy

    def set_data_cost(self, unary):
        """设置所有节点的一元代价。
        
        Args:
            unary: (节点数, 标签数) 代价数组。
        
        Raises:
            ValueError: 数组、索引或参数不符合要求时。
        """
        a = _numeric(unary, 'unary')
        if a.shape != (self.nb_sites, self.nb_labels):
            raise ShapeMismatchError('Unary shape must be (num_sites, num_labels)')
        self._core().set_data_cost(self._convert(a, _UNARY_FLOAT_PRECISION, 'unary'))

    def set_site_data_cost(self, site, label, e):
        """设置单个节点标签的一元代价。
        
        Args:
            site: 零基节点索引。
            label: 零基标签索引。
            e: 代价值。
        
        Raises:
            ValueError: 数组、索引或参数不符合要求时。
        """
        site = _index(site, self.nb_sites, 'site')
        label = _index(label, self.nb_labels, 'label')
        self._core().set_site_data_cost(site, label, self._convert(e, _UNARY_FLOAT_PRECISION, 'cost').item())

    def set_neighbor_pair(self, s1, s2, w):
        """添加一条带权图边。
        
        Args:
            s1: 较小节点索引。
            s2: 较大节点索引。
            w: 非负权重。
        
        Raises:
            ValueError: 数组、索引或参数不符合要求时。
        """
        self.set_all_neighbors(np.array([s1]), np.array([s2]), np.array([w]))

    def set_all_neighbors(self, s1, s2, w):
        """批量添加带权图边。
        
        Args:
            s1: 较小端点索引数组。
            s2: 较大端点索引数组。
            w: 同长度非负权重数组。
        
        Raises:
            ValueError: 数组、索引或参数不符合要求时。
        """
        a, b, weights = np.asarray(s1), np.asarray(s2), _numeric(w, 'weights')
        if a.ndim != 1 or b.shape != a.shape or weights.shape != a.shape:
            raise ShapeMismatchError('Endpoints and weights must be 1D arrays of equal length')
        if a.dtype.kind not in 'iu' or b.dtype.kind not in 'iu':
            raise DataTypeNotSupportedError('Edge endpoints must be integers')
        if ((a < 0) | (b < 0) | (a >= b) | (b >= self.nb_sites)).any():
            raise IndexOutOfBoundError('Edges require 0 <= site1 < site2 < num_sites')
        if (weights < 0).any():
            raise ValueError('Edge weights must be nonnegative')
        self._core().set_all_neighbors(np.ascontiguousarray(a, dtype=np.int32),
                                       np.ascontiguousarray(b, dtype=np.int32),
                                       self._convert(weights, _PAIRWISE_FLOAT_PRECISION, 'weights'))

    def set_smooth_cost(self, cost):
        """设置共享标签平滑代价矩阵。
        
        Args:
            cost: 对称、非负、零对角的标签代价矩阵。
        
        Raises:
            ValueError: 数组、索引或参数不符合要求时。
        """
        a = _numeric(cost, 'smooth cost')
        if a.shape != (self.nb_labels, self.nb_labels):
            raise ShapeMismatchError('Smooth cost shape must be (num_labels, num_labels)')
        if not np.array_equal(a, a.T) or (a < 0).any() or np.any(np.diag(a) != 0):
            raise ValueError('Smooth costs must be symmetric, nonnegative and have a zero diagonal')
        self._core().set_smooth_cost(self._convert(a, _SMOOTH_COST_PRECISION, 'smooth cost'))

    def set_pair_smooth_cost(self, l1, l2, cost):
        """对称设置两个标签之间的平滑代价。
        
        Args:
            l1: 第一个标签索引。
            l2: 第二个标签索引。
            cost: 非负代价，相同标签须为零。
        
        Raises:
            ValueError: 数组、索引或参数不符合要求时。
        """
        l1 = _index(l1, self.nb_labels, 'label1')
        l2 = _index(l2, self.nb_labels, 'label2')
        if cost < 0 or (l1 == l2 and cost != 0):
            raise ValueError('Smooth costs must be nonnegative with zero diagonal')
        e = self._convert(cost, _SMOOTH_COST_PRECISION, 'smooth cost').item()
        self._core().set_pair_smooth_cost(l1, l2, e)
        if l1 != l2:
            self._core().set_pair_smooth_cost(l2, l1, e)

    def set_smooth_cost_function(self, fun):
        """安装自定义平滑代价回调。
        
        Args:
            fun: 接收两个节点和两个标签并返回数值代价的可调用对象。
        
        Raises:
            TypeError: fun 不可调用时。
        
        Notes:
            回调代价需要有限且在安全范围内。
        """
        if not callable(fun):
            raise TypeError('Smooth cost function must be callable')
        # 避免包装对象与原生回调之间形成循环引用。
        scale = _SMOOTH_COST_PRECISION if self.energy_is_float else 1
        def callback(s1, s2, l1, l2):
            """转换自定义回调返回的代价。
            
            Args:
                s1: 第一个节点。
                s2: 第二个节点。
                l1: 第一个标签。
                l2: 第二个标签。
            
            Returns:
                量化后的整数代价。
            
            Raises:
                ValueError: 回调返回非有限或越界代价时。
            """
            v = float(fun(s1, s2, l1, l2)) * scale
            if not np.isfinite(v) or abs(v) > _MAX_COST:
                raise ValueError('Callback cost must be finite and within the supported range')
            return round(v)
        self._core().set_smooth_cost_function(callback)

    def expansion(self, niters=-1):
        """执行 alpha-expansion 优化。
        
        Args:
            niters: 迭代次数，-1 使用原生停止条件。
        
        Returns:
            恢复原代价尺度的能量。
        
        Raises:
            ValueError: 数组、索引或参数不符合要求时。
        """
        return self._back(self._core().expansion(_iterations(niters)))

    def swap(self, niters=-1):
        """执行 alpha-beta swap 优化。
        
        Args:
            niters: 迭代次数，-1 使用原生停止条件。
        
        Returns:
            恢复原代价尺度的能量。
        
        Raises:
            ValueError: 数组、索引或参数不符合要求时。
        """
        return self._back(self._core().swap(_iterations(niters)))

    def expansion_on_alpha(self, label):
        """针对指定标签执行一次扩展操作。
        
        Args:
            label: 目标标签索引。
        
        Returns:
            原生扩展操作返回值。
        
        Raises:
            ValueError: 数组、索引或参数不符合要求时。
        """
        return self._core().expansion_on_alpha(_index(label, self.nb_labels, 'label'))

    def alpha_beta_swap(self, l1, l2):
        """在两个标签之间执行一次交换操作。
        
        Args:
            l1: 第一个标签。
            l2: 第二个标签。
        
        Raises:
            ValueError: 数组、索引或参数不符合要求时。
        """
        self._core().alpha_beta_swap(_index(l1, self.nb_labels, 'label1'), _index(l2, self.nb_labels, 'label2'))

    def compute_energy(self):
        """计算当前标签的总能量。
        
        Returns:
            原代价尺度的总能量。
        """
        return self._back(self._core().compute_energy())

    def compute_data_energy(self):
        """计算当前标签的一元能量。
        
        Returns:
            原代价尺度的一元能量。
        """
        return self._back(self._core().compute_data_energy())

    def compute_smooth_energy(self):
        """计算当前标签的平滑能量。
        
        Returns:
            原代价尺度的平滑能量。
        """
        return self._back(self._core().compute_smooth_energy())

    def get_label_at_site(self, site):
        """查询单个节点的当前标签。
        
        Args:
            site: 零基节点索引。
        
        Returns:
            当前标签。
        
        Raises:
            ValueError: 数组、索引或参数不符合要求时。
        """
        return self._core().get_label_at_site(_index(site, self.nb_sites, 'site'))

    def get_labels(self):
        """导出当前所有节点标签。
        
        Returns:
            标签数组。
        """
        return self._core().get_labels()

    def init_label_at_site(self, site, label):
        """设置单个节点的初始标签。
        
        Args:
            site: 节点索引。
            label: 标签索引。
        
        Raises:
            ValueError: 数组、索引或参数不符合要求时。
        """
        self._core().init_label_at_site(_index(site, self.nb_sites, 'site'), _index(label, self.nb_labels, 'label'))


def _iterations(n):
    """校验迭代次数。
    
    Args:
        n: -1 或非负 int32 范围整数。
    
    Returns:
        Python 整数。
    
    Raises:
        ValueError: 数组、索引或参数不符合要求时。
    """
    if not isinstance(n, (int, np.integer)) or (n != -1 and not 0 <= n <= np.iinfo(np.int32).max):
        raise ValueError('Iterations must be -1 or a nonnegative int32 integer')
    return int(n)


def _grid_shape(height, width):
    """生成规则二维网格的零基节点索引。
    
    Args:
        height: 网格高度。
        width: 网格宽度。
    
    Returns:
        形状为 (height, width) 的 int32 索引数组。
    
    Raises:
        ValueError: 高宽无效时。
        OverflowError: 节点数超出 int32 时。
    """
    if not isinstance(height, (int, np.integer)) or not isinstance(width, (int, np.integer)) or height < 1 or width < 1:
        raise ValueError('Height and width must be positive integers')
    if height * width > np.iinfo(np.int32).max:
        raise OverflowError('Grid has too many sites')
    return np.arange(height * width, dtype=np.int32).reshape(height, width)


def get_images_edges_vh(height, width):
    """生成垂直和水平邻接边端点。
    
    Args:
        height: 网格高度。
        width: 网格宽度。
    
    Returns:
        垂直起点、水平起点、垂直终点、水平终点数组。
    
    Raises:
        ValueError: 数组、索引或参数不符合要求时。
    """
    idx = _grid_shape(height, width)
    return idx[:-1].ravel(), idx[:, :-1].ravel(), idx[1:].ravel(), idx[:, 1:].ravel()


def get_images_edges_diag(height, width):
    """生成两个对角方向的邻接边端点。
    
    Args:
        height: 网格高度。
        width: 网格宽度。
    
    Returns:
        右下起点、左下起点、右下终点、左下终点数组。
    
    Raises:
        ValueError: 数组、索引或参数不符合要求时。
    """
    idx = _grid_shape(height, width)
    return idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()


def cut_general_graph(edges, edge_weights, unary_cost, pairwise_cost=None,
                      n_iter=-1, algorithm='expansion', init_labels=None, down_weight_factor=None):
    """使用 GCO 对通用带权图进行标签优化。
    
    Args:
        edges: (M, 2) 端点递增的零基边。
        edge_weights: (M,) 非负边权。
        unary_cost: (N, K) 一元代价。
        pairwise_cost: 对称非负零对角代价矩阵，默认 Potts。
        n_iter: 迭代限制，-1 使用原生停止条件。
        algorithm: expansion 或 swap。
        init_labels: 可选初始标签。
        down_weight_factor: 可选正数代价缩放因子。
    
    Returns:
        (N,) 标签数组。
    
    Raises:
        ValueError: 数组、索引或参数不符合要求时。
        OverflowError: 代价或图规模超出安全范围时。
    """
    unary, weights, edges = _numeric(unary_cost, 'unary'), _numeric(edge_weights, 'weights'), np.asarray(edges)
    if unary.ndim != 2:
        raise ShapeMismatchError('Unary costs must be 2D')
    if edges.ndim != 2 or edges.shape[1] != 2 or weights.shape != (len(edges),):
        raise ShapeMismatchError('Edges must be (N, 2) and weights (N,)')
    smooth = np.ones((unary.shape[1], unary.shape[1]), dtype=np.int32) - np.eye(unary.shape[1], dtype=np.int32) if pairwise_cost is None else _numeric(pairwise_cost, 'smooth cost')
    if algorithm not in ('expansion', 'swap'):
        raise ValueError('Algorithm must be expansion or swap')
    is_float = any(a.dtype.kind == 'f' for a in (unary, weights, smooth))
    if down_weight_factor is not None:
        factor = float(down_weight_factor)
        if not np.isfinite(factor) or factor <= 0:
            raise ValueError('down_weight_factor must be finite and positive')
        unary, weights, is_float = unary / factor, weights / factor, True
    gc = GCO()
    gc.create_general_graph(*unary.shape, energy_is_float=is_float)
    try:
        gc.set_data_cost(unary)
        gc.set_all_neighbors(edges[:, 0], edges[:, 1], weights)
        gc.set_smooth_cost(smooth)
        if init_labels is not None:
            labels = np.asarray(init_labels)
            if labels.shape != (len(unary),):
                raise ShapeMismatchError('Initial labels must have one label per site')
            for i, label in enumerate(labels):
                gc.init_label_at_site(i, label)
        getattr(gc, algorithm)(n_iter)
        return gc.get_labels()
    finally:
        gc.destroy_graph()


def cut_grid_graph(unary_cost, pairwise_cost, cost_v, cost_h, cost_dr=None, cost_dl=None,
                   n_iter=-1, algorithm='expansion'):
    """对给定各方向边权的二维网格进行图割。
    
    Args:
        unary_cost: (H, W, K) 一元代价。
        pairwise_cost: 标签平滑矩阵。
        cost_v: (H-1, W) 垂直边权。
        cost_h: (H, W-1) 水平边权。
        cost_dr: 可选右下对角边权。
        cost_dl: 可选左下对角边权，须与 cost_dr 同时提供。
        n_iter: 迭代限制。
        algorithm: expansion 或 swap。
    
    Returns:
        展平的节点标签数组。
    
    Raises:
        ValueError: 数组、索引或参数不符合要求时。
    """
    unary = _numeric(unary_cost, 'unary')
    if unary.ndim != 3:
        raise ShapeMismatchError('Grid unary costs must be (height, width, labels)')
    h, w, labels = unary.shape
    vf, hf, vt, ht = get_images_edges_vh(h, w)
    arrays, expected = [np.asarray(cost_v), np.asarray(cost_h)], [(h-1, w), (h, w-1)]
    sources, targets = [vf, hf], [vt, ht]
    if (cost_dr is None) != (cost_dl is None):
        raise ValueError('Both diagonal weight arrays must be provided together')
    if cost_dr is not None:
        df, lf, dt, lt = get_images_edges_diag(h, w)
        arrays += [np.asarray(cost_dr), np.asarray(cost_dl)]
        expected += [(h-1, w-1), (h-1, w-1)]
        sources += [df, lf]; targets += [dt, lt]
    if any(a.shape != shape for a, shape in zip(arrays, expected)):
        raise ShapeMismatchError('Grid edge weight shapes do not match the grid')
    return cut_general_graph(np.column_stack((np.concatenate(sources), np.concatenate(targets))),
                             np.concatenate([a.ravel() for a in arrays]), unary.reshape(h*w, labels),
                             pairwise_cost, n_iter, algorithm)


def cut_grid_graph_simple(unary_cost, pairwise_cost, n_iter=-1, connect=4, algorithm='expansion'):
    """以默认方向边权执行规则二维网格图割。
    
    Args:
        unary_cost: (H, W, K) 一元代价。
        pairwise_cost: 标签平滑代价矩阵。
        n_iter: 迭代限制。
        connect: 四邻域或八邻域（4 或 8）。
        algorithm: expansion 或 swap。
    
    Returns:
        展平的标签数组。
    
    Raises:
        ValueError: 数组、索引或参数不符合要求时。
    
    Notes:
        八邻域对角边权为 sqrt(2)。
    """
    unary = _numeric(unary_cost, 'unary')
    if unary.ndim != 3 or connect not in (4, 8):
        raise ValueError('Unary must be 3D and connectivity must be 4 or 8')
    h, w, _ = unary.shape
    dtype = np.float64 if connect == 8 else unary.dtype
    v, horizontal = np.ones((h-1, w), dtype=dtype), np.ones((h, w-1), dtype=dtype)
    diag = np.full((h-1, w-1), np.sqrt(2)) if connect == 8 else None
    return cut_grid_graph(unary, pairwise_cost, v, horizontal, diag, diag, n_iter, algorithm)
