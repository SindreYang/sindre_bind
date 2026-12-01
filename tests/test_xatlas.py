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

@pytest.mark.parametrize("field,value", [
    ("resolution", 2**32-1), ("padding", 2**31), ("max_chart_size", 2**32-1),
    ("texels_per_unit", float("nan")), ("texels_per_unit", float("inf")),
    ("texels_per_unit", -1.0),
])
def test_invalid_pack_options(field,value):
    a=xatlas.Atlas()
    a.add_mesh(V,F)
    p=xatlas.PackOptions()
    setattr(p,field,value)
    with pytest.raises(ValueError):
        a.generate(pack_options=p)
    # Invalid options must not destroy the existing object or poison the next run.
    a.generate()
    assert np.isfinite(a.get_mesh(0)[2]).all()

def test_chart_image_repeated():
    a=xatlas.Atlas()
    a.add_mesh(V,F)
    p=xatlas.PackOptions()
    p.resolution=64
    p.create_image=True
    for _ in range(3):
        a.generate(pack_options=p)
        image=a.get_chart_image(0)
        assert image.shape==(a.height,a.width,3) and image.dtype==np.uint8
        assert np.isfinite(a.get_utilization(0))
