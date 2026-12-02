"""独立进程测量 CPU 几何模块耗时及峰值内存。"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

def grid(side,clip=False):
    """生成规则三角网格。

    Args:
        side: 每边顶点数。
        clip: 是否输出齐次裁剪坐标。
    """
    import numpy as np
    y,x=np.indices((side,side),dtype=np.float32)
    x=x.ravel()/(side-1); y=y.ravel()/(side-1)
    v=np.column_stack((x,y,np.zeros_like(x)))
    if clip:
        v[:,:2]=v[:,:2]*2-1
        v=np.column_stack((v,np.ones(len(v),np.float32)))
    i=np.arange(side*side,dtype=np.int64).reshape(side,side)[:-1,:-1].ravel()
    f=np.concatenate((np.column_stack((i,i+1,i+side)),np.column_stack((i+1,i+side+1,i+side))))
    return v,f

def run(case,size,threads,repeats):
    """执行单个性能用例并统计耗时和峰值内存。

    Args:
        case: 用例名称。
        size: 数据规模。
        threads: 线程数。
        repeats: 重复次数。
    """
    import numpy as np
    if case=="pymcubes":
        from sindre_bind.geometry import pymcubes as m
        x,y,z=np.ogrid[-1:1:complex(0,size),-1:1:complex(0,size),-1:1:complex(0,size)]
        data=(x*x+y*y+z*z-.64).astype(np.float32)
        call=lambda:m.marching_cubes(data,0.)
    elif case=="inpaint":
        from sindre_bind.geometry import mesh_inpaint as m
        v,f=grid(int(np.sqrt(size)))
        a=np.zeros((len(v),16),np.float32); a[::100]=1
        known=np.zeros(len(v),bool); known[::100]=True
        call=lambda:m.inpaint_vertex_attributes(v,f,a,known)
    elif case in ("backproject","backproject_highdim"):
        from sindre_bind.geometry import rasterizer as m
        v,f=grid(224,True)
        result=m.rasterize(v,f,size,size,threads=threads)
        channels=256 if case=="backproject_highdim" else 16
        image=np.ones((size,size,channels),np.float32)
        call=lambda:m.project_to_mesh(result,f,image,len(v),threads=threads)
    else:
        from sindre_bind.geometry import rasterizer as m
        v,f=grid(224,True)
        call=lambda:m.rasterize(v,f,size,size,threads=threads)
    times=[]
    for _ in range(repeats):
        t=time.perf_counter(); out=call(); times.append(time.perf_counter()-t)
        if case=="pymcubes": assert len(out[1])>0
        elif case=="inpaint": assert np.all(out[1]>0)
        elif case.startswith("backproject"):
            assert out[1].sum()>0
            # 分块校验，避免高级索引复制整个高维属性数组，污染峰值内存统计。
            for start in range(0,len(out[1]),4096):
                end=min(start+4096,len(out[1]))
                np.testing.assert_allclose(out[0][start:end][out[1][start:end]>0],1)
        else: assert out.mask.any()
        del out
    try:
        import resource
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    except ImportError:
        peak=None
    return dict(case=case,size=size,threads=threads,seconds=times,median_seconds=float(np.median(times)),peak_process_rss_mib=peak)

def main():
    """解析参数并在独立子进程执行基准。
    """
    p=argparse.ArgumentParser()
    p.add_argument("--case",choices=["pymcubes","inpaint","rasterizer","backproject","backproject_highdim"])
    p.add_argument("--size",type=int)
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--output",default="cpu-geometry-benchmarks.json")
    args=p.parse_args()
    if args.case:
        print(json.dumps(run(args.case,args.size,args.threads,args.repeats)))
        return
    cases=[("pymcubes",128,1),("pymcubes",256,1),("inpaint",100000,1),("inpaint",1000000,1)]
    cases.extend(("rasterizer",s,t) for s in (512,1024,2048) for t in (1,4))
    cases.extend(("backproject",s,1) for s in (512,1024,2048))
    cases.extend(("backproject_highdim",s,t) for s in (256,512) for t in (1,4))
    results=[]
    for c,s,t in cases:
        raw=subprocess.check_output([sys.executable,__file__,"--case",c,"--size",str(s),"--threads",str(t),"--repeats",str(args.repeats)],text=True)
        result=json.loads(raw); results.append(result); print(json.dumps(result),flush=True)
    Path(args.output).write_text(json.dumps(results,indent=2)+"\n")

if __name__=="__main__":
    main()
