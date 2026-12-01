import importlib.util
import os
import numpy as np
import pytest
if importlib.util.find_spec("sindre_bind._instant_meshes") is None:
    if os.environ.get("SINDRE_REQUIRE_CLASSICS") == "1":
        raise RuntimeError("required native Instant Meshes is missing")
    pytest.skip("Instant Meshes sources not staged", allow_module_level=True)
from sindre_bind.instant_meshes import remesh
V=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],dtype=float)
F=np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]],dtype=np.int64)
def test_remesh():
    a,b=remesh(V,F,target_vertex_count=50,posy=3,rosy=6,deterministic=True)
    assert a.shape[1]==3 and b.shape[1]==3 and len(a)>0 and len(b)>0
    assert b.max()<len(a)
@pytest.mark.parametrize("bad",[np.array([[0,1,-1]]),np.array([[0,1,2**32+2]]),np.array([[0.,1.,2.]])])
def test_invalid(bad):
    with pytest.raises(ValueError):
        remesh(V,bad)
