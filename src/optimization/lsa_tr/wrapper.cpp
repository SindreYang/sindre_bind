// LSA-TR 原生二值优化绑定，构造局部次模子问题并管理信赖域。
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>
#include <set>
#include "QPBO.h"

namespace py=pybind11;
using Real=py::array_t<double,py::array::c_style>;
using Edges=py::array_t<long long,py::array::c_style>;
using Labels=py::array_t<int,py::array::c_style>;
// 保存二次能量项的两个节点及系数。
struct Term {int a,b;double q;};
// 将 QPBO 内部错误转换为异常。
//
// Args:
//     msg: 原生错误消息。
//
// Raises:
//     std::runtime_error: 原生求解器报告错误时。
static void fail(const char* msg){throw std::runtime_error(msg);}

// 使用 Hamming 信赖域求解二值能量。
//
// Args:
//     unary: 连续 (N, 2) 双精度一元代价。
//     edges: 连续 (M, 2) 整数边，端点递增且唯一。
//     pairwise: 连续 (M, 2, 2) 逐边代价。
//     initial: 连续 (N,) 二值初始标签。
//     max_iterations: 正整数迭代限制。
//     tolerance: 非负收敛容差。
//     initial_penalty: 初始非负惩罚。
//
// Returns:
//     标签、能量和迭代次数组成的元组。
//
// Raises:
//     std::invalid_argument: 输入形状、索引或选项无效时。
//     std::runtime_error: 原生求解失败时。
//
// Notes:
//     求解阶段释放 GIL。
static py::tuple solve(Real unary,Edges edges,Real pairwise,Labels initial,
                       int max_iterations,double tolerance,double initial_penalty){
    auto u=unary.unchecked<2>();auto e=edges.unchecked<2>();
    auto p=pairwise.unchecked<3>();auto init=initial.unchecked<1>();
    auto n=u.shape(0),m=e.shape(0);
    if(n<1||n>std::numeric_limits<int>::max()/4||u.shape(1)!=2||
       m>std::numeric_limits<int>::max()/4||e.shape(1)!=2||
       p.shape(0)!=m||p.shape(1)!=2||p.shape(2)!=2||init.shape(0)!=n)
        throw std::invalid_argument("Invalid LSA-TR shapes or sizes");
    if(max_iterations<1||!std::isfinite(tolerance)||tolerance<0||
       !std::isfinite(initial_penalty)||initial_penalty<0||initial_penalty>1e100)
        throw std::invalid_argument("Invalid LSA-TR stopping options");
    auto check=[](double v){if(!std::isfinite(v)||std::abs(v)>1e100)
        throw std::invalid_argument("Costs must be finite and within 1e100");};
    std::vector<double> linear(n);
    std::vector<int> x(n);
    double constant=0,scale=0;
    for(py::ssize_t i=0;i<n;++i){
        check(u(i,0));check(u(i,1));constant+=u(i,0);
        linear[i]=u(i,1)-u(i,0);
        if(init(i)!=0&&init(i)!=1)throw std::invalid_argument("Initial labels must be 0 or 1");
        x[i]=init(i);
    }
    std::vector<Term> terms;terms.reserve(m);
    std::set<std::pair<int,int>> seen;
    bool has_super=false;
    for(py::ssize_t i=0;i<m;++i){
        if(e(i,0)<0||e(i,0)>=e(i,1)||e(i,1)>=n)throw std::invalid_argument("Invalid edge");
        int a=static_cast<int>(e(i,0)),b=static_cast<int>(e(i,1));
        if(!seen.emplace(a,b).second)throw std::invalid_argument("Duplicate edge");
        double v00=p(i,0,0),v01=p(i,0,1),v10=p(i,1,0),v11=p(i,1,1);
        check(v00);check(v01);check(v10);check(v11);
        constant+=v00;linear[a]+=v10-v00;linear[b]+=v01-v00;
        double q=(v11-v10)-(v01-v00);
        terms.push_back({a,b,q});
        has_super|=q>0;scale=std::max(scale,std::abs(q));
    }
    for(double v:linear)scale=std::max(scale,std::abs(v));
    auto energy=[&](const std::vector<int>& l){
        double en=constant;
        for(size_t i=0;i<l.size();++i)en+=linear[i]*l[i];
        for(auto t:terms)en+=t.q*l[t.a]*l[t.b];
        return en;
    };
    double current=energy(x),lambda=initial_penalty;
    if(!has_super)lambda=0;
    int iterations=0;
    {
        py::gil_scoped_release release;
        // Model: retain negative quadratic terms, linearize positive ones.
        std::vector<double> approx(n);
        std::vector<int> candidate(n);
        double min_penalty=std::max(scale*1e-12,1e-300);
        for(int it=0;it<max_iterations;++it){
            ++iterations;
            approx=linear;
            for(auto t:terms)if(t.q>0){
                approx[t.a]+=t.q*x[t.b];
                approx[t.b]+=t.q*x[t.a];
            }
            QPBO<double> q(static_cast<int>(n),m?m:1,fail);
            q.AddNode(static_cast<int>(n));
            for(int i=0;i<n;++i)q.AddUnaryTerm(i,x[i]?lambda:0,approx[i]+(x[i]?0:lambda));
            for(auto t:terms)if(t.q<0)q.AddPairwiseTerm(t.a,t.b,0,0,0,t.q);
            q.Solve();q.ComputeWeakPersistencies();
            bool changed=false;
            for(int i=0;i<n;++i){
                candidate[i]=q.GetLabel(i);
                if(candidate[i]<0||candidate[i]>1)throw std::runtime_error("Submodular LSA-TR subproblem returned partial labels");
                changed|=candidate[i]!=x[i];
            }
            if(!changed){
                if(lambda==0||!has_super)break;
                lambda=lambda<=min_penalty?0:lambda/2;
                continue;
            }
            double next=energy(candidate),predicted=0;
            for(int i=0;i<n;++i)predicted+=approx[i]*(x[i]-candidate[i]);
            for(auto t:terms)if(t.q<0)predicted+=t.q*(x[t.a]*x[t.b]-candidate[t.a]*candidate[t.b]);
            double actual=current-next;
            if(actual>0&&(!has_super||predicted>0)){
                x.swap(candidate);current=next;
                if(!has_super||actual<=tolerance)break;
                if(actual/predicted>0.25)lambda=lambda<=min_penalty?0:lambda/2;
                else lambda=std::max(min_penalty,lambda*2);
            }else{
                if(!has_super||predicted<=0)break;
                lambda=lambda>0?lambda*2:std::max(min_penalty,scale*1e-3);
                if(!std::isfinite(lambda)||lambda>1e100)break;
            }
        }
    }
    if(!std::isfinite(current))throw std::runtime_error("Nonfinite LSA-TR energy");
    py::array_t<int> labels(n);auto out=labels.mutable_unchecked<1>();
    for(py::ssize_t i=0;i<n;++i)out(i)=x[i];
    return py::make_tuple(labels,current,iterations);
}

PYBIND11_MODULE(_lsa_tr,m){
    m.doc()="LSA-TR 原生二值优化绑定，构造局部次模子问题并管理信赖域。";
    m.def("solve",&solve,py::arg("unary").noconvert(),py::arg("edges").noconvert(),
        py::arg("pairwise").noconvert(),py::arg("initial").noconvert(),
        py::arg("max_iterations"),py::arg("tolerance"),py::arg("initial_penalty"), R"doc(使用 Hamming 信赖域求解二值能量。

Args:
    unary: 连续 (N, 2) 双精度一元代价。
    edges: 连续 (M, 2) 整数边，端点递增且唯一。
    pairwise: 连续 (M, 2, 2) 逐边代价。
    initial: 连续 (N,) 二值初始标签。
    max_iterations: 正整数迭代限制。
    tolerance: 非负收敛容差。
    initial_penalty: 初始非负惩罚。

Returns:
    标签、能量和迭代次数组成的元组。

Raises:
    ValueError: 输入形状、索引或选项无效时。
    RuntimeError: 原生求解失败时。

Notes:
    求解阶段释放 GIL。)doc");
}
