"""与官方 PyMCubes 比较精度、拓扑及同环境性能。"""
import json
import time
from pathlib import Path

import mcubes as upstream
import numpy as np
from sindre_bind.geometry import pymcubes as native

def compare(volume,level):
    """比较相同阈值下的顶点和面索引。

    Args:
        volume: 三维标量场。
        level: 等值面阈值。
    """
    # The upstream 0.1.6 Cython wrapper accepts a C float, while our
    # native API deliberately accepts double. Compare exactly the same
    # representable isovalue without weakening the vertex tolerance.
    level = float(np.float32(level))
    ref_v,ref_f=upstream.marching_cubes(volume,level)
    v,f=native.marching_cubes(volume,level)
    np.testing.assert_array_equal(f,ref_f)
    np.testing.assert_allclose(v,ref_v,rtol=1e-12,atol=1e-12)

def main():
    """执行随机数据、平滑和体素规模对照。
    """
    rng=np.random.default_rng(0)
    for dtype in (np.float32,np.float64):
        for shape in ((2,2,2),(7,9,11),(11,7,9)):
            volume=rng.standard_normal(shape).astype(dtype)
            compare(volume,.15)
            compare(volume[:,::-1,:],-.1)
    # Gaussian and constrained smoothing are optional SciPy-based extensions.
    # Compare nonconstant fields, including a thin structure.
    for shape in ((15,17),(15,17,19)):
        a=np.zeros(shape,dtype=bool)
        a[tuple(slice(3,-3) for _ in shape)]=True
        a[tuple(slice(1,2) if i==0 else slice(4,-4) for i in range(len(shape)))]=True
        np.testing.assert_allclose(native.smooth_gaussian(a,1.25),
                                   upstream.smooth_gaussian(a,1.25),atol=1e-14,rtol=1e-14)
        np.testing.assert_allclose(native.smooth_constrained(a,max_iters=30,rel_tol=0),
                                   upstream.smooth_constrained(a,max_iters=30,rel_tol=0),atol=1e-10,rtol=1e-10)
    reports=[]
    for size in (128,256):
        x,y,z=np.ogrid[-1:1:complex(0,size),-1:1:complex(0,size),-1:1:complex(0,size)]
        for dtype in (np.float32,np.float64):
            volume=(x*x+y*y+z*z-.64).astype(dtype)
            compare(volume,0.)
            elapsed={"upstream":[],"native":[]}
            for _ in range(5):
                for name,module in (("upstream",upstream),("native",native)):
                    t=time.perf_counter()
                    v,f=module.marching_cubes(volume,0.)
                    elapsed[name].append(time.perf_counter()-t)
                    del v,f
            result={"size":size,"dtype":np.dtype(dtype).name,
                    "upstream_median_ms":float(np.median(elapsed["upstream"])*1000),
                    "native_median_ms":float(np.median(elapsed["native"])*1000),
                    "upstream_over_native":float(np.median(elapsed["upstream"])/np.median(elapsed["native"]))}
            print(json.dumps(result),flush=True)
            reports.append(result)
    Path("pymcubes-reference.json").write_text(json.dumps(reports,indent=2)+"\n")

if __name__=="__main__":
    main()
