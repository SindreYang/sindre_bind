"""Graph cut optimization with validated NumPy inputs and consistent cost scales."""
import numpy as np
from .gco import GCO as _GCOCore

_UNARY_FLOAT_PRECISION = 100000
_PAIRWISE_FLOAT_PRECISION = 1000
_SMOOTH_COST_PRECISION = 100
_MAX_COST = 1000000000


class PyGcoError(ValueError):
    pass


class ShapeMismatchError(PyGcoError):
    pass


class DataTypeNotSupportedError(PyGcoError):
    pass


class IndexOutOfBoundError(PyGcoError):
    pass


def _numeric(value, name):
    a = np.asarray(value)
    if a.dtype.kind not in 'if' or not np.isfinite(a).all():
        raise DataTypeNotSupportedError(f'{name} must contain finite signed integers or floats')
    return a


def _index(value, size, name):
    if not isinstance(value, (int, np.integer)) or not 0 <= value < size:
        raise IndexOutOfBoundError(f'{name} must be an integer in [0, {size})')
    return int(value)


class GCO:
    """Create a graph, set costs and optimize it. Call destroy_graph to release it."""
    def __init__(self):
        self._gc = None
        self.handle = None
        self.nb_sites = self.nb_labels = 0
        self.energy_is_float = False

    def create_general_graph(self, num_sites, num_labels, energy_is_float=False):
        for value, minimum, name in ((num_sites, 1, 'num_sites'), (num_labels, 2, 'num_labels')):
            if not isinstance(value, (int, np.integer)) or not minimum <= value <= np.iinfo(np.int32).max:
                raise ValueError(f'{name} must be an integer >= {minimum} within int32 range')
        self._gc = _GCOCore(int(num_sites), int(num_labels))
        self.nb_sites, self.nb_labels = int(num_sites), int(num_labels)
        self.energy_is_float = bool(energy_is_float)
        self.handle = id(self._gc)

    def destroy_graph(self):
        self._gc = None
        self.handle = None
        self.nb_sites = self.nb_labels = 0

    def _core(self):
        if self._gc is None:
            raise RuntimeError('Graph has not been created or has been destroyed')
        return self._gc

    def _convert(self, value, scale, name):
        a = _numeric(value, name)
        if not self.energy_is_float and a.dtype.kind == 'f' and (a != np.trunc(a)).any():
            raise ValueError('Fractional costs require energy_is_float=True')
        scaled = a.astype(np.float64) * (scale if self.energy_is_float else 1)
        if not np.isfinite(scaled).all() or (np.abs(scaled) > _MAX_COST).any():
            raise OverflowError(f'{name} exceeds supported range after scaling')
        return np.ascontiguousarray(np.rint(scaled), dtype=np.int32)

    def _back(self, energy):
        return energy / _UNARY_FLOAT_PRECISION if self.energy_is_float else energy

    def set_data_cost(self, unary):
        a = _numeric(unary, 'unary')
        if a.shape != (self.nb_sites, self.nb_labels):
            raise ShapeMismatchError('Unary shape must be (num_sites, num_labels)')
        self._core().set_data_cost(self._convert(a, _UNARY_FLOAT_PRECISION, 'unary'))

    def set_site_data_cost(self, site, label, e):
        site = _index(site, self.nb_sites, 'site')
        label = _index(label, self.nb_labels, 'label')
        self._core().set_site_data_cost(site, label, self._convert(e, _UNARY_FLOAT_PRECISION, 'cost').item())

    def set_neighbor_pair(self, s1, s2, w):
        self.set_all_neighbors(np.array([s1]), np.array([s2]), np.array([w]))

    def set_all_neighbors(self, s1, s2, w):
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
        a = _numeric(cost, 'smooth cost')
        if a.shape != (self.nb_labels, self.nb_labels):
            raise ShapeMismatchError('Smooth cost shape must be (num_labels, num_labels)')
        if not np.array_equal(a, a.T) or (a < 0).any() or np.any(np.diag(a) != 0):
            raise ValueError('Smooth costs must be symmetric, nonnegative and have a zero diagonal')
        self._core().set_smooth_cost(self._convert(a, _SMOOTH_COST_PRECISION, 'smooth cost'))

    def set_pair_smooth_cost(self, l1, l2, cost):
        l1 = _index(l1, self.nb_labels, 'label1')
        l2 = _index(l2, self.nb_labels, 'label2')
        if cost < 0 or (l1 == l2 and cost != 0):
            raise ValueError('Smooth costs must be nonnegative with zero diagonal')
        e = self._convert(cost, _SMOOTH_COST_PRECISION, 'smooth cost').item()
        self._core().set_pair_smooth_cost(l1, l2, e)
        if l1 != l2:
            self._core().set_pair_smooth_cost(l2, l1, e)

    def set_smooth_cost_function(self, fun):
        if not callable(fun):
            raise TypeError('Smooth cost function must be callable')
        # Avoid a reference cycle between this object and the native callback.
        scale = _SMOOTH_COST_PRECISION if self.energy_is_float else 1
        def callback(s1, s2, l1, l2):
            v = float(fun(s1, s2, l1, l2)) * scale
            if not np.isfinite(v) or abs(v) > _MAX_COST:
                raise ValueError('Callback cost must be finite and within the supported range')
            return round(v)
        self._core().set_smooth_cost_function(callback)

    def expansion(self, niters=-1):
        return self._back(self._core().expansion(_iterations(niters)))

    def swap(self, niters=-1):
        return self._back(self._core().swap(_iterations(niters)))

    def expansion_on_alpha(self, label):
        return self._core().expansion_on_alpha(_index(label, self.nb_labels, 'label'))

    def alpha_beta_swap(self, l1, l2):
        self._core().alpha_beta_swap(_index(l1, self.nb_labels, 'label1'), _index(l2, self.nb_labels, 'label2'))

    def compute_energy(self):
        return self._back(self._core().compute_energy())

    def compute_data_energy(self):
        return self._back(self._core().compute_data_energy())

    def compute_smooth_energy(self):
        return self._back(self._core().compute_smooth_energy())

    def get_label_at_site(self, site):
        return self._core().get_label_at_site(_index(site, self.nb_sites, 'site'))

    def get_labels(self):
        return self._core().get_labels()

    def init_label_at_site(self, site, label):
        self._core().init_label_at_site(_index(site, self.nb_sites, 'site'), _index(label, self.nb_labels, 'label'))


def _iterations(n):
    if not isinstance(n, (int, np.integer)) or (n != -1 and not 0 <= n <= np.iinfo(np.int32).max):
        raise ValueError('Iterations must be -1 or a nonnegative int32 integer')
    return int(n)


def _grid_shape(height, width):
    if not isinstance(height, (int, np.integer)) or not isinstance(width, (int, np.integer)) or height < 1 or width < 1:
        raise ValueError('Height and width must be positive integers')
    if height * width > np.iinfo(np.int32).max:
        raise OverflowError('Grid has too many sites')
    return np.arange(height * width, dtype=np.int32).reshape(height, width)


def get_images_edges_vh(height, width):
    idx = _grid_shape(height, width)
    return idx[:-1].ravel(), idx[:, :-1].ravel(), idx[1:].ravel(), idx[:, 1:].ravel()


def get_images_edges_diag(height, width):
    idx = _grid_shape(height, width)
    return idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()


def cut_general_graph(edges, edge_weights, unary_cost, pairwise_cost=None,
                      n_iter=-1, algorithm='expansion', init_labels=None, down_weight_factor=None):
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
    unary = _numeric(unary_cost, 'unary')
    if unary.ndim != 3 or connect not in (4, 8):
        raise ValueError('Unary must be 3D and connectivity must be 4 or 8')
    h, w, _ = unary.shape
    dtype = np.float64 if connect == 8 else unary.dtype
    v, horizontal = np.ones((h-1, w), dtype=dtype), np.ones((h, w-1), dtype=dtype)
    diag = np.full((h-1, w-1), np.sqrt(2)) if connect == 8 else None
    return cut_grid_graph(unary, pairwise_cost, v, horizontal, diag, diag, n_iter, algorithm)
