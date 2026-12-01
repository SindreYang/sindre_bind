// QPBO 原生二值优化绑定，保留未确定标签及能量下界。
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <set>
#include "QPBO.h"
namespace py=pybind11;
using Real=py::array_t<double,py::array::c_style>;
using Edges=py::array_t<long long,py::array::c_style>;
// 将 QPBO 错误转换为异常。
//
// Args:
//     msg: 原生错误消息。
//
// Raises:
//     std::runtime_error: 原生求解器报告错误时。
static void error(const char* msg){throw std::runtime_error(msg);}
// 执行 QPBO 屋顶对偶优化。
//
// Args:
//     unary: 连续 (N, 2) 双精度一元代价。
//     edges: 连续 (M, 2) 整数边，端点递增且唯一。
//     pairwise: 连续 (M, 2, 2) 逐边代价。
//     weak: 是否计算弱持久性标签。
//
// Returns:
//     标签及能量下界的元组；-1 表示未确定标签。
//
// Raises:
//     std::invalid_argument: 输入形状、索引或选项无效时。
//     std::runtime_error: 原生求解失败时。
//
// Notes:
//     原生求解阶段释放 GIL。
static py::tuple solve(Real unary,Edges edges,Real pairwise,bool weak){
    auto u=unary.unchecked<2>(); auto e=edges.unchecked<2>(); auto p=pairwise.unchecked<3>();
    auto n=u.shape(0),m=e.shape(0);
    if(n<1||n>std::numeric_limits<int>::max()/4||u.shape(1)!=2||
       m>std::numeric_limits<int>::max()/4||e.shape(1)!=2||p.shape(0)!=m||p.shape(1)!=2||p.shape(2)!=2)
        throw std::invalid_argument("Invalid QPBO input shapes or sizes");
    auto check=[](double v){if(!std::isfinite(v)||std::abs(v)>1e100)throw std::invalid_argument("Invalid QPBO cost");};
    for(py::ssize_t i=0;i<n;++i){check(u(i,0));check(u(i,1));}
    std::set<std::pair<long long,long long>> seen;
    for(py::ssize_t i=0;i<m;++i){
        if(e(i,0)<0||e(i,0)>=e(i,1)||e(i,1)>=n||!seen.emplace(e(i,0),e(i,1)).second)
            throw std::invalid_argument("Edges must be unique and satisfy 0 <= a < b < N");
        for(int a=0;a<2;++a)for(int b=0;b<2;++b)check(p(i,a,b));
    }
    QPBO<double> q(static_cast<int>(n),m?m:1,error);
    q.AddNode(static_cast<int>(n));
    for(py::ssize_t i=0;i<n;++i)q.AddUnaryTerm(static_cast<int>(i),u(i,0),u(i,1));
    for(py::ssize_t i=0;i<m;++i)q.AddPairwiseTerm(static_cast<int>(e(i,0)),static_cast<int>(e(i,1)),p(i,0,0),p(i,0,1),p(i,1,0),p(i,1,1));
    py::array_t<int> labels(n); auto out=labels.mutable_unchecked<1>(); double bound;
    {py::gil_scoped_release release; q.Solve(); bound=q.ComputeTwiceLowerBound()/2.0;
     if(weak)q.ComputeWeakPersistencies();
     for(py::ssize_t i=0;i<n;++i)out(i)=q.GetLabel(static_cast<int>(i));}
    if(!std::isfinite(bound))throw std::runtime_error("Nonfinite QPBO lower bound");
    return py::make_tuple(labels,bound);
}
PYBIND11_MODULE(_qpbo,m){
    m.doc()="QPBO 原生二值优化绑定，保留未确定标签及能量下界。";
    m.def("solve",&solve,py::arg("unary").noconvert(),py::arg("edges").noconvert(),py::arg("pairwise").noconvert(),py::arg("weak")=true, R"doc(执行 QPBO 屋顶对偶优化。

Args:
    unary: 连续 (N, 2) 双精度一元代价。
    edges: 连续 (M, 2) 整数边，端点递增且唯一。
    pairwise: 连续 (M, 2, 2) 逐边代价。
    weak: 是否计算弱持久性标签。

Returns:
    标签及能量下界的元组；-1 表示未确定标签。

Raises:
    ValueError: 输入形状、索引或选项无效时。
    RuntimeError: 原生求解失败时。

Notes:
    原生求解阶段释放 GIL。)doc");
}
