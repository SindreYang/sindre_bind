"""Compare the vendored PyMCubes core against the published upstream wheel."""
import json
import time
from pathlib import Path

import mcubes as upstream
import numpy as np
from sindre_bind import pymcubes as native

def compare(volume,level):
    # The upstream 0.1.6 Cython wrapper accepts a C float, while our
    # native API deliberately accepts double. Compare exactly the same
    # representable isovalue without weakening the vertex tolerance.
    level = float(np.float32(level))
    ref_v,ref_f=upstream.marching_cubes(volume,level)
    v,f=native.marching_cubes(volume,level)
    np.testing.assert_array_equal(f,ref_f)
    np.testing.assert_allclose(v,ref_v,rtol=1e-12,atol=1e-12)

def main():
    rng=np.random.default_rng(0)
    for dtype in (np.float32,np.float64):
        for shape in ((2,2,2),(7,9,11),(11,7,9)):
            volume=rng.standard_normal(shape).astype(dtype)
            compare(volume,.15)
            compare(volume[:,::-1,:],-.1)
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
