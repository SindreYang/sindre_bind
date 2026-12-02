"""验证 DenseCRF 推理、非法输入及生命周期。"""
import importlib.util
import os
import numpy as np
import pytest
if importlib.util.find_spec("sindre_bind.optimization._densecrf") is None:
    if os.environ.get("SINDRE_REQUIRE_CLASSICS") == "1":
        raise RuntimeError("required native DenseCRF is missing")
    pytest.skip("DenseCRF sources not staged", allow_module_level=True)
from sindre_bind.optimization.densecrf import DenseCRF

def test_densecrf():
    """验证均值场推理形状及概率归一化。"""
    unary = np.array([[0,1],[1,0],[0,2]],dtype=np.float32)
    x = DenseCRF(3,2)
    x.set_unary(unary)
    expected = np.exp(-unary)
    expected /= expected.sum(axis=1,keepdims=True)
    np.testing.assert_allclose(x.inference(0),expected,atol=1e-6)
    x.add_features(np.arange(3,dtype=np.float32).reshape(-1,1),weight=1)
    q = x.inference(5)
    assert q.shape == (3,2) and np.isfinite(q).all()
    np.testing.assert_allclose(q.sum(axis=1),1,atol=1e-6)

def test_invalid():
    """验证非法维度和非有限输入被拒绝。"""
    with pytest.raises(ValueError): DenseCRF(0,2)
    x = DenseCRF(3,2)
    with pytest.raises(ValueError): x.set_unary(np.zeros((2,3)))
    with pytest.raises(ValueError): x.add_features(np.full((3,1),np.nan))
    with pytest.raises(ValueError): x.add_features(np.full((3,1),1e20))
    with pytest.raises(ValueError): x.inference(-1)

def test_repeat():
    """验证重复构造及推理。"""
    for _ in range(100):
        test_densecrf()
