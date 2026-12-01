import numpy as np
import pytest

from sindre_bind import xatlas

V = np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]], dtype=np.float64)
F = np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]], dtype=np.int64)

def test_parametrize():
    mapping, indices, uv = xatlas.parametrize(V, F)
    assert len(mapping) == len(uv) and len(indices) == len(F)
    assert np.isfinite(uv).all()
    assert mapping.max() < len(V) and indices.max() < len(mapping)

@pytest.mark.parametrize("bad", [np.array([[0,1,-1]]), np.array([[0,1,2**32+2]]), np.array([[0.,1.,2.]]), np.empty((0,3),dtype=int)])
def test_reject_before_narrowing(bad):
    with pytest.raises(ValueError):
        xatlas.parametrize(V, bad)

def test_atlas_lifecycle():
    a = xatlas.Atlas()
    with pytest.raises((IndexError, RuntimeError)):
        a.get_mesh(0)
    a.add_mesh(V,F)
    a.generate()
    mapping, f, uv = a.get_mesh(0)
    assert np.isfinite(uv).all()
    a.generate()
    assert np.isfinite(a.get_mesh(0)[2]).all()
    assert np.isfinite(uv).all()
