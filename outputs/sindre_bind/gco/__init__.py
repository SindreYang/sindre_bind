# -*- coding: utf-8 -*-


import numpy as np
from .gco import GCO as _GCOCore

# ----------------------------------------------------------------------
#  Constants (same as official pygco)
# ----------------------------------------------------------------------
_UNARY_FLOAT_PRECISION = 100000      # 1e5
_PAIRWISE_FLOAT_PRECISION = 1000     # 1e3
_SMOOTH_COST_PRECISION = 100         # 1e2
_SMALL_CONSTANT = 1e-10

_int_types = [np.int64, np.int32, np.int64, np.longlong]   # 移除 np.int
_float_types = [float, np.float32, np.float64]            # 使用 Python 内置 float
if hasattr(np, "float128"):
    _float_types.append(np.float128)


# ----------------------------------------------------------------------
#  Exception classes
# ----------------------------------------------------------------------
class PyGcoError(Exception):
    """Base exception for pygco errors."""

    def __init__(self, msg=""):
        self.msg = msg

    def __str__(self):
        return repr(self.msg)


class ShapeMismatchError(PyGcoError):
    """Raised when array shapes do not match expected dimensions."""
    pass


class DataTypeNotSupportedError(PyGcoError):
    """Raised when an unsupported data type is provided."""
    pass


class IndexOutOfBoundError(PyGcoError):
    """Raised when a site or label index is out of bounds."""
    pass


# ----------------------------------------------------------------------
#  GCO class (high-level wrapper with automatic scaling)
# ----------------------------------------------------------------------
class GCO(object):
    """Graph cut optimization for multi-label energy minimization.

    This class wraps the pybind11-based GCoptimizationGeneralGraph and provides
    automatic scaling for floating-point energies to avoid integer overflow.
    The API is identical to the official pygco.GCO class.

    Attributes:
        nb_sites (int): Number of sites (nodes) in the graph.
        nb_labels (int): Number of labels per site.
        energy_is_float (bool): Whether energies are floating-point.
        handle (int): Dummy handle for compatibility.
    """

    def __init__(self):
        """Initialize an uninitialized GCO instance."""
        self._gc = None               # Underlying pybind11 GCO object
        self.handle = None            # Dummy handle for compatibility
        self.nb_sites = 0
        self.nb_labels = 0
        self.energy_is_float = False
        self.smooth_cost_fun = None

        # Temporary arrays for compatibility with existing code
        self.temp_array = np.empty(1, dtype=np.int64)
        self.energy_temp_array = np.empty(1, dtype=np.longlong)

    def create_general_graph(self, num_sites, num_labels, energy_is_float=False):
        """Create a general graph with specified number of sites and labels.

        Args:
            num_sites (int): Number of nodes.
            num_labels (int): Number of labels per node.
            energy_is_float (bool, optional): If True, energies are treated as
                floating-point and will be automatically scaled to integers
                before optimization. Defaults to False.
        """
        self._gc = _GCOCore(int(num_sites), int(num_labels))
        self.nb_sites = int(num_sites)
        self.nb_labels = int(num_labels)
        self.energy_is_float = energy_is_float
        self.handle = id(self._gc)   # Dummy handle

    def destroy_graph(self):
        """Release the underlying C++ graph object."""
        if self._gc:
            del self._gc
            self._gc = None
            self.handle = None

    # ------------------------------------------------------------------
    #  Internal conversion helpers (same as official)
    # ------------------------------------------------------------------
    def _convert_unary_array(self, e):
        """Convert unary cost array to integer array with scaling."""
        if self.energy_is_float:
            return (e * _UNARY_FLOAT_PRECISION).astype(np.int64)
        else:
            return e.astype(np.int64)

    def _convert_unary_term(self, e):
        """Convert a single unary cost to integer."""
        if self.energy_is_float:
            return np.int64(e * _UNARY_FLOAT_PRECISION)
        else:
            return np.int64(e)

    def _convert_pairwise_array(self, e):
        """Convert edge weight array to integer array with scaling."""
        if self.energy_is_float:
            return (e * _PAIRWISE_FLOAT_PRECISION).astype(np.int64)
        else:
            return e.astype(np.int64)

    def _convert_pairwise_term(self, e):
        """Convert a single edge weight to integer."""
        if self.energy_is_float:
            return np.int64(e * _PAIRWISE_FLOAT_PRECISION)
        else:
            return np.int64(e)

    def _convert_smooth_cost_array(self, e):
        """Convert smooth cost matrix to integer array with scaling."""
        if self.energy_is_float:
            return (e * _SMOOTH_COST_PRECISION).astype(np.int64)
        else:
            return e.astype(np.int64)

    def _convert_smooth_cost_term(self, e):
        """Convert a single smooth cost to integer."""
        if self.energy_is_float:
            return np.int64(e * _SMOOTH_COST_PRECISION)
        else:
            return np.int64(e)

    def _convert_energy_back(self, e):
        """Convert internal integer energy back to original scale."""
        if self.energy_is_float:
            return float(e) / _UNARY_FLOAT_PRECISION
        else:
            return e

    # ------------------------------------------------------------------
    #  Public API methods
    # ------------------------------------------------------------------
    def set_data_cost(self, unary):
        """Set unary potentials for all sites.

        Args:
            unary (ndarray): 2D array of shape (num_sites, num_labels).

        Raises:
            ShapeMismatchError: If the shape does not match.
        """
        if (self.nb_sites, self.nb_labels) != unary.shape:
            raise ShapeMismatchError(
                "Shape of unary potentials does not match the graph."
            )
        self._unary = self._convert_unary_array(unary)
        self._gc.set_data_cost(self._unary)

    def set_site_data_cost(self, site, label, e):
        """Set unary potential for a single site and label.

        Args:
            site (int): Site index.
            label (int): Label index.
            e (float or int): Cost value.

        Raises:
            IndexOutOfBoundError: If site or label is out of bounds.
        """
        if site >= self.nb_sites or site < 0 or label < 0 or label >= self.nb_labels:
            raise IndexOutOfBoundError()
        self._gc.set_site_data_cost(
            np.int64(site), np.int64(label), self._convert_unary_term(e)
        )

    def set_neighbor_pair(self, s1, s2, w):
        """Add an undirected edge between two sites.

        Args:
            s1 (int): First site (must be < s2).
            s2 (int): Second site.
            w (float or int): Edge weight.

        Raises:
            IndexOutOfBoundError: If sites are out of range or s1 >= s2.
        """
        if not (0 <= s1 < s2 < self.nb_sites):
            raise IndexOutOfBoundError()
        self._gc.set_neighbor_pair(
            np.int64(s1), np.int64(s2), self._convert_pairwise_term(w)
        )

    def set_all_neighbors(self, s1, s2, w):
        """Batch add edges.

        Args:
            s1 (ndarray): 1D array of first endpoints.
            s2 (ndarray): 1D array of second endpoints (each > corresponding s1).
            w (ndarray): 1D array of edge weights.

        Raises:
            IndexOutOfBoundError: If any site index is out of bounds.
        """
        if s1.min() < 0 or s1.max() >= self.nb_sites or s2.min() < 0 or s2.max() >= self.nb_sites:
            raise IndexOutOfBoundError()
        self._edge_s1 = s1.astype(np.int64)
        self._edge_s2 = s2.astype(np.int64)
        self._edge_w = self._convert_pairwise_array(w)
        self._gc.set_all_neighbors(self._edge_s1, self._edge_s2, self._edge_w)

    def set_smooth_cost(self, cost):
        """Set pairwise smooth cost matrix.

        Args:
            cost (ndarray): Square symmetric matrix of shape (num_labels, num_labels).

        Raises:
            DataTypeNotSupportedError: If matrix is not square or symmetric.
            ShapeMismatchError: If size does not match num_labels.
        """
        if cost.shape[0] != cost.shape[1] or (cost != cost.T).any():
            raise DataTypeNotSupportedError(
                "Cost matrix not square or not symmetric"
            )
        if cost.shape[0] != self.nb_labels:
            raise ShapeMismatchError(
                "Cost matrix not of size nb_labels * nb_labels"
            )
        self._smoothCost = self._convert_smooth_cost_array(cost)
        self._gc.set_smooth_cost(self._smoothCost)

    def set_pair_smooth_cost(self, l1, l2, cost):
        """Set smooth cost for a specific label pair.

        Args:
            l1 (int): First label.
            l2 (int): Second label.
            cost (float or int): Smooth cost.

        Raises:
            IndexOutOfBoundError: If label index is out of bounds.
        """
        if not (0 <= l1 < self.nb_labels) or not (0 <= l2 < self.nb_labels):
            raise IndexOutOfBoundError()
        self._gc.set_pair_smooth_cost(
            np.int64(l1), np.int64(l2), self._convert_smooth_cost_term(cost)
        )

    def set_smooth_cost_function(self, fun):
        """Set a smooth cost function.

        Args:
            fun (callable): Function with signature (site1, site2, label1, label2) -> cost.
        """
        # Wrap the Python function to apply scaling if needed
        def _typesafe(s1, s2, l1, l2):
            return self._convert_smooth_cost_term(fun(s1, s2, l1, l2))

        self._gc.set_smooth_cost_function(_typesafe)

    def expansion(self, niters=-1):
        """Run alpha-expansion algorithm.

        Args:
            niters (int, optional): Maximum number of iterations. -1 means converge.

        Returns:
            float: Final total energy.
        """
        e = self._gc.expansion(int(niters))
        self.energy_temp_array[0] = e
        return self._convert_energy_back(e)

    def expansion_on_alpha(self, label):
        """Perform a single alpha-expansion move for a specific label.

        Args:
            label (int): Label to expand.

        Returns:
            bool: True if energy decreased, False otherwise.

        Raises:
            IndexOutOfBoundError: If label is out of range.
        """
        if not (0 <= label < self.nb_labels):
            raise IndexOutOfBoundError()
        success = self._gc.expansion_on_alpha(np.int64(label))
        self.temp_array[0] = 1 if success else 0
        return success

    def swap(self, niters=-1):
        """Run alpha-beta swap algorithm.

        Args:
            niters (int, optional): Maximum number of iterations. -1 means converge.

        Returns:
            float: Final total energy.
        """
        e = self._gc.swap(int(niters))
        self.energy_temp_array[0] = e
        return self._convert_energy_back(e)

    def alpha_beta_swap(self, l1, l2):
        """Perform a single alpha-beta swap for a pair of labels.

        Args:
            l1 (int): First label.
            l2 (int): Second label.

        Raises:
            IndexOutOfBoundError: If label index is out of bounds.
        """
        if not (0 <= l1 < self.nb_labels) or not (0 <= l2 < self.nb_labels):
            raise IndexOutOfBoundError()
        self._gc.alpha_beta_swap(np.int64(l1), np.int64(l2))

    def compute_energy(self):
        """Compute total energy of current labeling.

        Returns:
            float: Total energy.
        """
        e = self._gc.compute_energy()
        self.energy_temp_array[0] = e
        return self._convert_energy_back(e)

    def compute_data_energy(self):
        """Compute data energy part of current labeling.

        Returns:
            float: Data energy.
        """
        e = self._gc.compute_data_energy()
        self.energy_temp_array[0] = e
        return self._convert_energy_back(e)

    def compute_smooth_energy(self):
        """Compute smooth energy part of current labeling.

        Returns:
            float: Smooth energy.
        """
        e = self._gc.compute_smooth_energy()
        self.energy_temp_array[0] = e
        return self._convert_energy_back(e)

    def get_label_at_site(self, site):
        """Get label of a single site.

        Args:
            site (int): Site index.

        Returns:
            int: Label.

        Raises:
            IndexOutOfBoundError: If site is out of range.
        """
        if not (0 <= site < self.nb_sites):
            raise IndexOutOfBoundError()
        label = self._gc.get_label_at_site(np.int64(site))
        self.temp_array[0] = label
        return label

    def get_labels(self):
        """Get labels for all sites.

        Returns:
            ndarray: 1D integer array of shape (num_sites,).
        """
        return self._gc.get_labels()

    def init_label_at_site(self, site, label):
        """Initialize label for a specific site.

        Args:
            site (int): Site index.
            label (int): Label index.

        Raises:
            IndexOutOfBoundError: If site or label is out of bounds.
        """
        if not (0 <= site < self.nb_sites) or not (0 <= label < self.nb_labels):
            raise IndexOutOfBoundError()
        self._gc.init_label_at_site(np.int64(site), np.int64(label))


# ----------------------------------------------------------------------
#  Helper functions for grid graphs (compatible with official API)
# ----------------------------------------------------------------------
def get_images_edges_vh(height, width):
    """Generate vertical and horizontal edges for a grid graph (4‑connectivity).

    Args:
        height (int): Number of rows.
        width (int): Number of columns.

    Returns:
        tuple: Four 1D arrays: (v_from, h_from, v_to, h_to). Each array contains
        the starting and ending indices of vertical/horizontal edges.
    """
    idxs = np.arange(height * width).reshape(height, width)
    v_edges_from = idxs[:-1, :].flatten()
    v_edges_to = idxs[1:, :].flatten()
    h_edges_from = idxs[:, :-1].flatten()
    h_edges_to = idxs[:, 1:].flatten()
    return v_edges_from, h_edges_from, v_edges_to, h_edges_to


def get_images_edges_diag(height, width):
    """Generate diagonal edges for a grid graph (8‑connectivity supplement).

    Args:
        height (int): Number of rows (>=2).
        width (int): Number of columns (>=2).

    Returns:
        tuple: Four 1D arrays: (dr_from, dl_from, dr_to, dl_to). dr = down-right,
        dl = down-left.
    """
    idxs = np.arange(height * width).reshape(height, width)
    dr_edges_from = idxs[:-1, :-1].flatten()
    dr_edges_to = idxs[1:, 1:].flatten()
    dl_edges_to = idxs[1:, :-1].flatten()
    dl_edges_from = idxs[:-1, 1:].flatten()
    return dr_edges_from, dl_edges_from, dr_edges_to, dl_edges_to


# ----------------------------------------------------------------------
#  High-level convenience functions
# ----------------------------------------------------------------------
def cut_general_graph(
        edges,
        edge_weights,
        unary_cost,
        pairwise_cost=None,
        n_iter=-1,
        algorithm="expansion",
        init_labels=None,
        down_weight_factor=None,
):
    """Apply multi-label graph cuts to an arbitrary graph.

    Args:
        edges (ndarray): (n_edges, 2) integer array, each row (from, to) with from < to.
        edge_weights (ndarray): (n_edges,) float or int edge weights.
        unary_cost (ndarray): (n_sites, n_labels) unary potentials.
        pairwise_cost (ndarray, optional): (n_labels, n_labels) smooth cost matrix.
        n_iter (int, optional): Number of iterations (-1 for convergence). Default -1.
        algorithm (str, optional): 'expansion' or 'swap'. Default 'expansion'.
        init_labels (ndarray, optional): (n_sites,) initial labels.
        down_weight_factor (float, optional): Scaling factor to avoid overflow.
            If None, it is automatically computed.

    Returns:
        ndarray: (n_sites,) integer labels after optimization.
    """
    energy_is_float = (
            (unary_cost.dtype in _float_types)
            or (edge_weights.dtype in _float_types)
            or (pairwise_cost is not None and pairwise_cost.dtype in _float_types)
    )

    # Check consistent types
    type_not_in = not all(
        arr.dtype in _int_types for arr in [unary_cost, edge_weights]
    )
    if pairwise_cost is not None:
        type_not_in = type_not_in or (pairwise_cost.dtype not in _int_types)
    if not energy_is_float and type_not_in:
        raise DataTypeNotSupportedError(
            "Unary and pairwise potentials should have consistent types. "
            "Either integers or floats. Mixed types or other types are not supported."
        )

    n_sites, n_labels = unary_cost.shape

    if down_weight_factor is None:
        max_arr = np.abs(unary_cost).max()
        max_arr = max(max_arr, np.abs(edge_weights).max())
        if pairwise_cost is not None:
            max_arr = max(max_arr, pairwise_cost.max())
        down_weight_factor = max_arr + _SMALL_CONSTANT

    gc = GCO()
    gc.create_general_graph(n_sites, n_labels, energy_is_float)
    gc.set_data_cost(unary_cost / down_weight_factor)
    gc.set_all_neighbors(edges[:, 0], edges[:, 1], edge_weights / down_weight_factor)
    if pairwise_cost is not None:
        gc.set_smooth_cost(pairwise_cost)

    if init_labels is not None:
        for i, lab in enumerate(init_labels):
            gc.init_label_at_site(i, int(lab))

    if algorithm == "expansion":
        gc.expansion(n_iter)
    else:
        gc.swap(n_iter)

    labels = gc.get_labels()
    gc.destroy_graph()
    return labels


def cut_grid_graph(
        unary_cost,
        pairwise_cost,
        cost_v,
        cost_h,
        cost_dr=None,
        cost_dl=None,
        n_iter=-1,
        algorithm="expansion",
):
    """Apply multi-label graph cuts to a grid graph with custom edge weights.

    Args:
        unary_cost (ndarray): (height, width, n_labels) unary potentials.
        pairwise_cost (ndarray): (n_labels, n_labels) smooth cost matrix.
        cost_v (ndarray): (height-1, width) vertical edge weights.
        cost_h (ndarray): (height, width-1) horizontal edge weights.
        cost_dr (ndarray, optional): (height-1, width-1) down-right diagonal weights.
        cost_dl (ndarray, optional): (height-1, width-1) down-left diagonal weights.
        n_iter (int, optional): Number of iterations (-1 for convergence). Default -1.
        algorithm (str, optional): 'expansion' or 'swap'. Default 'expansion'.

    Returns:
        ndarray: (height*width,) flattened labels.
    """
    energy_is_float = (
            (unary_cost.dtype in _float_types)
            or (pairwise_cost.dtype in _float_types)
            or (cost_v.dtype in _float_types)
            or (cost_h.dtype in _float_types)
    )

    type_not_in = not all(
        arr.dtype in _int_types
        for arr in [unary_cost, pairwise_cost, cost_v, cost_h]
    )
    if not energy_is_float and type_not_in:
        raise DataTypeNotSupportedError(
            "Unary and pairwise potentials should have consistent types. "
            "Either integers or floats. Mixed types or other types are not supported."
        )

    height, width, n_labels = unary_cost.shape

    gc = GCO()
    gc.create_general_graph(height * width, n_labels, energy_is_float)
    gc.set_data_cost(unary_cost.reshape(height * width, n_labels))

    v_from, h_from, v_to, h_to = get_images_edges_vh(height, width)
    v_w = cost_v.flatten()
    h_w = cost_h.flatten()
    assert len(v_from) == len(v_w), "Edge count mismatch for vertical edges"
    assert len(h_from) == len(h_w), "Edge count mismatch for horizontal edges"

    edges_from = np.r_[v_from, h_from]
    edges_to = np.r_[v_to, h_to]
    edges_w = np.r_[v_w, h_w]

    if cost_dr is not None and cost_dl is not None:
        dr_from, dl_from, dr_to, dl_to = get_images_edges_diag(height, width)
        dr_w = cost_dr.flatten()
        dl_w = cost_dl.flatten()
        assert len(dr_from) == len(dr_w), "Edge count mismatch for dr edges"
        assert len(dl_from) == len(dl_w), "Edge count mismatch for dl edges"
        edges_from = np.r_[edges_from, dr_from, dl_from]
        edges_to = np.r_[edges_to, dr_to, dl_to]
        edges_w = np.r_[edges_w, dr_w, dl_w]

    gc.set_all_neighbors(edges_from, edges_to, edges_w)
    gc.set_smooth_cost(pairwise_cost)

    if algorithm == "expansion":
        gc.expansion(n_iter)
    else:
        gc.swap(n_iter)

    labels = gc.get_labels()
    gc.destroy_graph()
    return labels


def cut_grid_graph_simple(
        unary_cost, pairwise_cost, n_iter=-1, connect=4, algorithm="expansion"
):
    """Apply multi-label graph cuts to a grid graph with unit edge weights.

    This is a simplified version of cut_grid_graph where all edge weights are 1
    (or sqrt(2) for diagonals in 8‑connectivity).

    Args:
        unary_cost (ndarray): (height, width, n_labels) unary potentials.
        pairwise_cost (ndarray): (n_labels, n_labels) smooth cost matrix.
        n_iter (int, optional): Number of iterations (-1 for convergence). Default -1.
        connect (int, optional): 4 or 8. Default 4.
        algorithm (str, optional): 'expansion' or 'swap'. Default 'expansion'.

    Returns:
        ndarray: (height*width,) flattened labels.
    """
    height, width, n_labels = unary_cost.shape
    cost_v = np.ones((height - 1, width), dtype=unary_cost.dtype)
    cost_h = np.ones((height, width - 1), dtype=unary_cost.dtype)

    if connect == 8:
        cost_diag_dr = np.full((height - 1, width - 1), np.sqrt(2), dtype=unary_cost.dtype)
        cost_diag_dl = np.full((height - 1, width - 1), np.sqrt(2), dtype=unary_cost.dtype)
    else:
        cost_diag_dr = cost_diag_dl = None

    return cut_grid_graph(
        unary_cost, pairwise_cost, cost_v, cost_h,
        cost_diag_dr, cost_diag_dl, n_iter, algorithm
    )