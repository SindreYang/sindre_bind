"""四个经典原生算法的固定输入性能与资源生命周期验收。"""
import argparse
import gc
import json
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
from time import perf_counter

import numpy as np

BACKENDS = ("densecrf", "instant_meshes", "xatlas", "lkh")


def sphere(level):
    """生成闭合八面体细分球，避免外部模型和随机拓扑。

    Args:
        level: 细分次数。

    Returns:
        顶点和三角面数组。
    """
    v = [[1.,0,0],[-1.,0,0],[0,1.,0],[0,-1.,0],[0,0,1.],[0,0,-1.]]
    f = [(0,2,4),(2,1,4),(1,3,4),(3,0,4),
         (2,0,5),(1,2,5),(3,1,5),(0,3,5)]
    for _ in range(level):
        edges = {}
        out = []
        def mid(a,b):
            """复用边中点并投影至单位球面。

            Args:
                a: 边起点索引。
                b: 边终点索引。
            """
            key = tuple(sorted((a,b)))
            if key not in edges:
                q = np.asarray(v[a])+v[b]
                edges[key] = len(v)
                v.append((q/np.linalg.norm(q)).tolist())
            return edges[key]
        for a,b,c in f:
            ab,bc,ca = mid(a,b),mid(b,c),mid(c,a)
            out.extend(((a,ab,ca),(ab,b,bc),(ca,bc,c),(ab,bc,ca)))
        f = out
    return np.asarray(v,dtype=np.float32),np.asarray(f,dtype=np.int32)


def make_case(name, size):
    """构造可重复的算法调用和结果验证函数。

    Args:
        name: 后端名。
        size: 点数、节点数或球面细分级别。

    Returns:
        调用函数及输入规模元数据。
    """
    rng = np.random.default_rng(4129)
    if name == "densecrf":
        from sindre_bind.optimization.densecrf import DenseCRF
        unary = rng.random((size,8),dtype=np.float32)
        features = rng.random((size,3),dtype=np.float32)*8
        def run():
            """执行一次固定输入并验证结果。"""
            model= DenseCRF(size,8)
            model.set_unary(unary)
            model.add_features(features,weight=1)
            result=model.inference(5)
            assert result.shape == unary.shape and np.isfinite(result).all()
            np.testing.assert_allclose(result.sum(axis=1),1,atol=2e-5)
        return run, {"points":size,"classes":8,"iterations":5}
    if name == "lkh":
        from sindre_bind.optimization.lkh import solve_tsp
        # Integer rounded Euclidean circle; optimum is the perimeter, up to rounding.
        theta=np.arange(size)*2*np.pi/size
        xy=np.column_stack((np.cos(theta),np.sin(theta)))
        d=np.rint(np.linalg.norm(xy[:,None]-xy[None,:],axis=2)*1000).astype(np.int64)
        perimeter=int(d[np.arange(size),np.roll(np.arange(size),-1)].sum())
        def run():
            """执行一次固定输入并验证结果。"""
            t=solve_tsp(d,runs=1)
            assert t[0]==t[-1] and np.array_equal(np.sort(t[:-1]),np.arange(size))
            assert int(d[t[:-1],t[1:]].sum()) <= perimeter
        return run, {"nodes":size,"runs":1,"reference_perimeter":perimeter}
    v,f=sphere(size)
    if name == "instant_meshes":
        from sindre_bind.geometry.instant_meshes import remesh
        def run():
            """执行一次固定输入并验证结果。"""
            a,b=remesh(v,f,target_vertex_count=max(50,len(v)//2),posy=3,rosy=6,deterministic=True)
            assert len(a) and len(b) and np.isfinite(a).all()
            assert b.shape[1]==3 and b.min()>=0 and b.max()<len(a)
    else:
        from sindre_bind.geometry.xatlas import parametrize
        def run():
            """执行一次固定输入并验证结果。"""
            m,b,uv=parametrize(v,f)
            assert len(m)==len(uv) and len(b)==len(f) and np.isfinite(uv).all()
            assert m.min()>=0 and m.max()<len(v) and b.min()>=0 and b.max()<len(m)
    return run, {"vertices":len(v),"faces":len(f),"subdivision":size}


def rss_bytes():
    """读取 Linux 当前 RSS，不使用历史峰值。

    Returns:
        RSS 字节数。
    """
    with open("/proc/self/statm",encoding="ascii") as stream:
        return int(stream.read().split()[1])*os.sysconf("SC_PAGE_SIZE")


def measure(name, size, repeats, lifecycle):
    """测量端到端耗时和预热后的重复调用 RSS。

    Args:
        name: 后端名。
        size: 输入规模。
        repeats: 计时次数。
        lifecycle: 额外生命周期重复次数。

    Returns:
        可序列化的测量结果。
    """
    run, meta = make_case(name,size)
    for _ in range(3):
        run()
    gc.collect()
    start_rss=rss_bytes()
    timings=[]
    for _ in range(repeats):
        start=perf_counter()
        run()
        timings.append(perf_counter()-start)
    samples=[start_rss]
    for i in range(lifecycle):
        run()
        if (i+1)%10==0 or i+1==lifecycle:
            gc.collect()
            samples.append(rss_bytes())
    return {"backend":name,"input":meta,"times_s":timings,
            "median_s":statistics.median(timings),"max_s":max(timings),
            "rss_bytes":samples,"rss_growth_bytes":samples[-1]-samples[0],
            "lifecycle_calls":lifecycle}


def main():
    """执行独立进程基准或 LeakSanitizer 生命周期用例。"""
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--child",choices=BACKENDS)
    p.add_argument("--size",type=int)
    p.add_argument("--repeats",type=int,default=5)
    p.add_argument("--lifecycle",type=int,default=30)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--leak",action="store_true")
    p.add_argument("--baseline",action="store_true")
    p.add_argument("--scoped-leak",action="store_true")
    a=p.parse_args()
    if a.repeats<1 or a.lifecycle<0:
        p.error("invalid repeat count")
    if a.child:
        if a.baseline or a.scoped_leak:
            import ctypes
            check=ctypes.CDLL(None).__lsan_do_recoverable_leak_check
            check.restype=ctypes.c_int
            check.argtypes=[]
            run,meta=make_case(a.child,a.size)
            # 两组均进行相同预热，避免首次 NumPy/Python 类型初始化污染对照。
            for _ in range(3):
                run()
            gc.collect()
            if not a.baseline:
                for _ in range(a.lifecycle):
                    run()
                gc.collect()
            status=check()
            result={"backend":a.child,"input":meta,"baseline":a.baseline,
                    "lifecycle_calls":0 if a.baseline else a.lifecycle,"lsan_status":status}
            a.output.write_text(json.dumps(result,indent=2),encoding="utf-8")
            print(json.dumps(result),flush=True)
            if status:
                raise SystemExit(23)
            return
        result=measure(a.child,a.size,a.repeats,a.lifecycle)
        a.output.write_text(json.dumps(result,indent=2),encoding="utf-8")
        print(json.dumps(result),flush=True)
        return
    a.output.mkdir(parents=True,exist_ok=True)
    scales={"densecrf":(2000,20000,100000),"instant_meshes":(2,4,5),
            "xatlas":(2,4,5),"lkh":(32,128,512)}
    results=[]
    errors=[]
    for name,sizes in scales.items():
        for size in sizes[:1] if a.leak else sizes:
            output=a.output/f"{name}-{size}.json"
            command=[sys.executable,"-X","faulthandler",str(Path(__file__).resolve()),
                     "--child",name,"--size",str(size),"--output",str(output),
                     "--repeats",str(1 if a.leak else a.repeats),
                     "--lifecycle",str(20 if a.leak else (a.lifecycle if size==sizes[0] else 0))]
            if a.leak:
                # Keep unsuppressed LSan logs for both the loaded/warmed baseline
                # and workload. Check while Python is alive, before shutdown noise.
                baseline=a.output/f"{name}-{size}-baseline.json"
                base_command=command.copy()
                base_command[base_command.index(str(output))]=str(baseline)
                base_command += ["--baseline"]
                env=dict(os.environ,ASAN_OPTIONS="detect_leaks=1:halt_on_error=1:leak_check_at_exit=0",LSAN_OPTIONS="exitcode=23:report_objects=0")
                with (a.output/f"{name}-baseline.log").open("w") as log:
                    result=subprocess.run(base_command,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1200)
                baseline_log=(a.output/f"{name}-baseline.log").read_text(encoding="utf-8",errors="replace")
                baseline_match=re.findall(r"SUMMARY: AddressSanitizer: (\d+) byte\(s\) leaked in (\d+) allocation\(s\)",baseline_log)
                baseline_bytes=max((int(item[0]) for item in baseline_match),default=0)
                if result.returncode not in (0,23) or (result.returncode==23 and not baseline_match):
                    errors.append({"backend":name,"size":size,"error":"baseline LSan process failed without a leak summary","code":result.returncode})
                command += ["--scoped-leak"]
                workload_code=0
                try:
                    with (a.output/f"{name}-workload.log").open("w") as log:
                        workload=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1200)
                        workload_code=workload.returncode
                except subprocess.TimeoutExpired as exc:
                    errors.append({"backend":name,"size":size,"error":str(exc)})
                workload_log=(a.output/f"{name}-workload.log").read_text(encoding="utf-8",errors="replace")
                workload_match=re.findall(r"SUMMARY: AddressSanitizer: (\d+) byte\(s\) leaked in (\d+) allocation\(s\)",workload_log)
                workload_bytes=max((int(item[0]) for item in workload_match),default=0)
                if workload_code not in (0,23) or (workload_code==23 and not workload_match):
                    errors.append({"backend":name,"size":size,"error":"workload LSan process failed without a leak summary","code":workload_code})
                if workload_bytes>baseline_bytes:
                    errors.append({"backend":name,"size":size,"error":"incremental native leak exceeds warmed CPython baseline","baseline_bytes":baseline_bytes,"workload_bytes":workload_bytes})
                if output.exists():
                    result_data=json.loads(output.read_text(encoding="utf-8"))
                    result_data.update({"baseline_lsan_bytes":baseline_bytes,"workload_lsan_bytes":workload_bytes,
                                        "incremental_lsan_bytes":max(0,workload_bytes-baseline_bytes)})
                    results.append(result_data)
                for name_log in (f"{name}-baseline.log",f"{name}-workload.log"):
                    print((a.output/name_log).read_text(encoding="utf-8",errors="replace"),flush=True)
                continue
            try:
                subprocess.run(command,check=True,timeout=1200)
            except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as exc:
                errors.append({"backend":name,"size":size,"error":str(exc)})
            if output.exists():
                results.append(json.loads(output.read_text(encoding="utf-8")))
    report={"platform":platform.platform(),"python":sys.version,"leak_mode":a.leak,
            "results":results,"errors":errors}
    (a.output/"summary.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    if errors:
        raise SystemExit(f"{len(errors)} benchmark/leak subprocesses failed")


if __name__=="__main__":
    main()
