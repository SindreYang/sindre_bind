"""Reproducible native MeshFix crash, timeout and memory stress scenarios.

Run one case per process to contain a fatal native error. No patient data is
included. For local real cases, supply NPZ files containing vertices and faces.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from sindre_bind.meshfix import MeshFix


def tetra():
    return (np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]]),
            np.array([[0,2,1],[0,1,3],[1,2,3],[2,0,3]], dtype=np.int32))


def validate(v, f):
    assert v.ndim == f.ndim == 2 and v.shape[1] == f.shape[1] == 3
    assert np.isfinite(v).all()
    if f.size:
        assert f.min() >= 0 and f.max() < len(v)
        assert np.all(f[:,0] != f[:,1])
        assert np.all(f[:,1] != f[:,2])
        assert np.all(f[:,0] != f[:,2])


def rss_bytes():
    if sys.platform.startswith("linux"):
        return int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    return None


def cycle(i):
    v, f = tetra()
    v += i % 7
    mesh = MeshFix(v, f[:-1])
    assert mesh.fill_holes()
    assert mesh.clean()
    assert not mesh.fill_holes()
    assert mesh.join_components() == 0
    a, b = mesh.to_numpy()
    validate(a,b)
    assert len(b) == 4


def lifetime():
    for i in range(200):
        cycle(i)
    gc.collect()
    start = rss_bytes()
    samples = []
    for i in range(1000):
        cycle(i)
        if (i+1) % 100 == 0:
            gc.collect()
            samples.append(rss_bytes())
    if start is not None and not os.environ.get("ASAN_OPTIONS"):
        # RSS is a coarse smoke test, not a proof of no leaks. The allocator
        # may keep pages cached, so allow 32 MiB after warm-up.
        assert samples[-1] - start < 32 * 1024**2, samples
    return {"cycles":1000, "rss_start":start, "rss_samples":samples}


def threads():
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(cycle, range(200)))
    return {"threads":4, "operations":200}


def grid(n):
    x, y = np.meshgrid(np.arange(n, dtype=float), np.arange(n, dtype=float))
    v = np.column_stack((x.ravel(), y.ravel(), .1*np.sin(x.ravel()/20)*np.cos(y.ravel()/20)))
    i = np.arange(n*n, dtype=np.int32).reshape(n,n)[:-1,:-1].ravel()
    f = np.vstack((np.column_stack((i,i+1,i+n+1)), np.column_stack((i,i+n+1,i+n))))
    # Remove one interior triangle, keeping the long outside boundary open.
    hole = (n//2)*(n-1) + n//2
    f = np.delete(f, hole, axis=0)
    return v, f


def grid_case(n):
    v,f = grid(n)
    mesh = MeshFix(v,f)
    assert mesh.fill_holes(max_edges=3)
    a,b = mesh.to_numpy()
    validate(a,b)
    assert len(b) == len(f)+1
    assert not mesh.fill_holes(max_edges=3)
    assert mesh.remove_small_components() == 0
    assert mesh.join_components() == 0
    return {"input_vertices":len(v), "input_faces":len(f), "output_faces":len(b), "rss":rss_bytes()}


def pathological():
    errors = 0
    calls = 0
    for seed in range(24):
        rng = np.random.default_rng(seed)
        v,f = tetra()
        v = v @ rng.normal(size=(3,3)) + rng.normal(size=3)
        if seed % 6 == 0:
            v[1] = v[0]                     # coincident vertices
        elif seed % 6 == 1:
            v[2] = (v[0]+v[1])/2           # collinear face
        elif seed % 6 == 2:
            f = np.vstack((f, f[0]))         # duplicate / nonmanifold edge
        elif seed % 6 == 3:
            v = np.vstack((v, v+.13))        # intersecting components
            f = np.vstack((f, f+4))
        elif seed % 6 == 4:
            f[0] = f[0,::-1]                # inconsistent orientation
        else:
            f = f[:-1]                     # open boundary
        f = f[rng.permutation(len(f))]
        for op in ("fill", "clean", "join", "repair"):
            print(f"seed={seed} operation={op}", flush=True)
            calls += 1
            try:
                mesh = MeshFix(v,f)
                if op == "fill":
                    mesh.fill_holes(max_edges=12)
                elif op == "clean":
                    mesh.clean()
                elif op == "join":
                    mesh.join_components(max_distance=.5)
                else:
                    mesh.repair(remove_small=False)
            except (ValueError, RuntimeError):
                errors += 1
                continue
            validate(*mesh.to_numpy())
        # A failed case must not poison native global state for the next one.
        cycle(seed)
    return {"seeds":24, "native_calls":calls, "controlled_errors":errors}


def real_case(path, operation):
    with np.load(path, allow_pickle=False) as data:
        v, f = data["vertices"], data["faces"]
    mesh = MeshFix(v,f)
    try:
        if operation == "fill":
            result = mesh.fill_holes(max_edges=100)
        elif operation == "clean":
            result = mesh.clean()
        elif operation == "join":
            result = mesh.join_components(max_distance=.5)
        else:
            mesh.repair(remove_small=False)
            result = True
    except (ValueError, RuntimeError) as exc:
        return {"case":str(path), "operation":operation, "controlled_error":str(exc)}
    a,b = mesh.to_numpy()
    validate(a,b)
    return {"case":str(path),"operation":operation,"result":result,
            "input_faces":len(f),"output_faces":len(b),"rss":rss_bytes()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=["lifetime","threads","pathological","grid","million","real"])
    parser.add_argument("--input", type=Path)
    parser.add_argument("--operation", choices=["fill","clean","join","repair"], default="fill")
    args = parser.parse_args()
    started = time.perf_counter()
    if args.scenario == "real":
        if args.input is None:
            parser.error("real requires --input")
        result = real_case(args.input,args.operation)
    elif args.scenario == "million":
        result = grid_case(709)  # 1,002,527 triangles after removing one face
    elif args.scenario == "grid":
        result = grid_case(225)  # 100,351 faces
    else:
        result = globals()[args.scenario]()
    result["seconds"] = round(time.perf_counter()-started,3)
    print("STRESS_RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
