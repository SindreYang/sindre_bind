"""可复现的原生求解器性能基准。

在 Linux 已安装的库上运行，按独立子进程验证正确性、耗时与峰值内存。"""
import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
from time import perf_counter

import numpy as np

METHODS = ('gco', 'trws', 'qpbo', 'lsa_tr', 'srmp', 'srmp_general', 'region_push_relabel', 'touch_expand')


def case(method, size, repeats):
    """构造固定随机输入并测量指定求解器。
    
    Args:
        method: 求解器名称。
        size: 请求节点数。
        repeats: 重复测量次数。
    
    Returns:
        正确性、耗时及峰值 RSS 的字典。
    """
    rng = np.random.default_rng(20261202)
    if method in ('region_push_relabel','touch_expand'):
        from sindre_bind import optimization
        side = max(2, int(size**(1/3)))
        shape=(side,side,side)
        target=rng.integers(0,2,shape,dtype=np.int16)
        if method=='region_push_relabel':
            source=(1-target)*20; sink=target*20
            weights=[np.ones(tuple(s-(j==axis) for j,s in enumerate(shape)),dtype=np.int64) for axis in range(3)]
            def solve():
                """运行当前场景指定的求解器。
                
                Returns:
                    原生标签或优化结果。
                """
                return optimization.region_push_relabel.solve(source,sink,weights)
        else:
            terminal=(2*target-1)*20
            def solve():
                """运行当前场景指定的求解器。
                
                Returns:
                    原生标签或优化结果。
                """
                return optimization.touch_expand.solve(terminal,1)
        expected=sum(int(np.count_nonzero(np.diff(target,axis=a))) for a in range(3))
        def verify(r):
            """核对标签和可用的原始能量指标。
            
            Args:
                r: 当前求解器的返回结果。
            
            Returns:
                能量指标字典。
            """
            assert np.array_equal(r.labels,target), method
            assert r.energy==expected, (r.energy,expected)
            return {'energy':float(r.energy)}
        count=target.size
    else:
        from sindre_bind.optimization import gco
        count=size
        target=rng.integers(0,2,size,dtype=np.int64)
        unary=np.column_stack((target*20,(1-target)*20))
        edges=np.column_stack((np.arange(size-1),np.arange(1,size)))
        weights=np.ones(size-1,dtype=np.int64)
        smooth=np.array([[0,1],[1,0]],dtype=np.int64)
        expected=int(np.count_nonzero(np.diff(target)))
        if method=='gco':
            def solve():
                """运行当前场景指定的求解器。
                
                Returns:
                    原生标签或优化结果。
                """
                return gco.cut_general_graph(edges,weights,unary,smooth)
            def verify(r):
                """核对标签和可用的原始能量指标。
                
                Args:
                    r: 当前求解器的返回结果。
                
                Returns:
                    能量指标字典。
                """
                assert np.array_equal(r,target)
                return {'energy':expected}
        else:
            from sindre_bind.optimization import GraphCut
            problem=GraphCut(unary,edges,weights,smooth)
            if method in ('srmp', 'srmp_general'):
                from sindre_bind.optimization import srmp
                u=unary.astype(np.float64); w=weights.astype(np.float64); p=smooth.astype(np.float64)
                if method=='srmp':
                    def solve():
                        """运行当前场景指定的求解器。
                        
                        Returns:
                            原生标签或优化结果。
                        """
                        return srmp.solve_pairwise(u,edges,w,p)
                else:
                    def solve():
                        """运行当前场景指定的求解器。
                        
                        Returns:
                            原生标签或优化结果。
                        """
                        return srmp.solve(u,((edge,weight*p) for edge,weight in zip(edges,w)))
            else:
                def solve():
                    """运行当前场景指定的求解器。
                    
                    Returns:
                        原生标签或优化结果。
                    """
                    return problem.solve(method=method)
            def verify(r):
                """核对标签和可用的原始能量指标。
                
                Args:
                    r: 当前求解器的返回结果。
                
                Returns:
                    能量指标字典。
                """
                assert np.array_equal(r.labels,target), method
                assert r.energy==expected,(r.energy,expected)
                if r.lower_bound is not None: assert r.lower_bound<=r.energy+1e-7
                return {'energy':float(r.energy)}
    verify(solve())
    timings=[]
    for _ in range(repeats):
        start=perf_counter(); result=solve(); timings.append(perf_counter()-start)
        quality=verify(result)
        del result
    import resource
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(method=method, requested_size=size, actual_size=int(count), repeats=repeats,
                median_ms=1000*statistics.median(timings), min_ms=1000*min(timings),
                max_ms=1000*max(timings), peak_process_rss_kib=int(rss), **quality)


def main():
    """解析基准参数并隔离运行各测试，输出 JSON 报告。"""
    p=argparse.ArgumentParser()
    p.add_argument('--sizes',nargs='+',type=int,default=[1000,10000])
    p.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS))
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--output',default='benchmark.json')
    p.add_argument('--compiler',default='unknown')
    p.add_argument('--worker',action='store_true')
    a=p.parse_args()
    if a.repeats<1 or any(n<2 for n in a.sizes): p.error('positive repeats and sizes >= 2 required')
    if a.worker:
        print(json.dumps(case(a.methods[0],a.sizes[0],a.repeats)))
        return
    results=[]
    for method in a.methods:
        for size in a.sizes:
            cmd=[sys.executable,__file__,'--worker','--methods',method,'--sizes',str(size),'--repeats',str(a.repeats)]
            try:
                r=subprocess.run(cmd,capture_output=True,text=True,timeout=180,check=True)
                row=json.loads(r.stdout.strip().splitlines()[-1])
                row['status']='passed'
            except (subprocess.SubprocessError,ValueError,IndexError) as exc:
                row={'method':method,'requested_size':size,'status':'failed','error':str(exc),
                     'stderr':str(getattr(exc,'stderr',''))[-4000:]}
            results.append(row)
            print(json.dumps(row),flush=True)
    report={'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,
            'compiler':a.compiler,'commit':os.environ.get('GITHUB_SHA'),'results':results}
    # 在同一机器、同一输入下比较 SRMP 两个入口。
    comparison=[]
    for size in a.sizes:
        old=next((r for r in results if r['method']=='srmp_general' and r['requested_size']==size and r['status']=='passed'),None)
        new=next((r for r in results if r['method']=='srmp' and r['requested_size']==size and r['status']=='passed'),None)
        if old and new:
            assert old['energy']==new['energy']
            comparison.append({'size':size,'general_ms':old['median_ms'],'batch_ms':new['median_ms'],'speedup':old['median_ms']/new['median_ms'],'general_rss_kib':old['peak_process_rss_kib'],'batch_rss_kib':new['peak_process_rss_kib']})
    report['srmp_comparison']=comparison
    for row in comparison: print('SRMP_COMPARISON '+json.dumps(row),flush=True)
    with open(a.output,'w',encoding='utf8') as file: json.dump(report,file,indent=2)
    if any(r['status']!='passed' for r in results): raise SystemExit(1)


if __name__=='__main__':main()
