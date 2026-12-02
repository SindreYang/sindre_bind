"""验证 xatlas UV 参数化、图集生命周期及参数边界。"""
import numpy as np
import pytest

from sindre_bind.geometry import xatlas

V = np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]], dtype=np.float64)
F = np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]], dtype=np.int64)

def test_parametrize():
    """验证 UV 坐标及顶点映射。"""
    mapping, indices, uv = xatlas.parametrize(V, F)
    assert len(mapping) == len(uv) and len(indices) == len(F)
    assert np.isfinite(uv).all()
    assert mapping.max() < len(V) and indices.max() < len(mapping)

@pytest.mark.parametrize("bad", [np.array([[0,1,-1]]), np.array([[0,1,2**32+2]]), np.array([[0.,1.,2.]]), np.empty((0,3),dtype=int)])
def test_reject_before_narrowing(bad):
    """验证索引在窄化前被检查。

    Args:
        bad: 非法面索引。
    """
    with pytest.raises(ValueError):
        xatlas.parametrize(V, bad)

def test_atlas_lifecycle():
    """验证图集重复生成及返回数组独立性。"""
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
    """验证非法打包参数不破坏图集状态。

    Args:
        field: 参数属性名。
        value: 非法参数值。
    """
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
    """验证重复生成图集图像。"""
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
