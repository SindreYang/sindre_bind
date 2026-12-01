// SRMP 原生离散能量优化绑定，支持高阶因子与批量成对因子。
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>
#include "SRMP.h"

namespace py=pybind11;
using Arr=py::array_t<double,py::array::c_style>;
using Scope=py::array_t<int,py::array::c_style>;
// 构建稠密高阶因子并执行 SRMP。
//
// Args:
//     unary: 连续 (N, K) 一元代价。
//     scopes: 各因子的零基 int32 节点索引。
//     costs: 按索引轴顺序展平的因子代价。
//     iterations: 正整数迭代上限。
//     tolerance: 非负容差。
//
// Returns:
//     近似标签与能量下界。
//
// Raises:
//     std::invalid_argument: 输入形状、索引或选项无效时。
//     std::runtime_error: 原生求解失败时。
//     std::overflow_error: 代价表超过预算时。
//
// Notes:
//     独立复制可变代价缓冲区。
static py::tuple solve(const Arr& unary,const std::vector<Scope>& scopes,const std::vector<Arr>& costs,int iterations,double tolerance){
    if(unary.ndim()!=2||unary.shape(0)<1||unary.shape(0)>10000000||unary.shape(1)<2||unary.shape(1)>4096||scopes.size()!=costs.size()||iterations<1||!std::isfinite(tolerance)||tolerance<0)
        throw std::invalid_argument("Invalid SRMP input or iteration controls");
    int n=static_cast<int>(unary.shape(0)), k=static_cast<int>(unary.shape(1));
    if(unary.size()>20000000)throw std::overflow_error("SRMP unary budget exceeded");
    size_t total=static_cast<size_t>(unary.size());
    auto check=[](const Arr& a){for(py::ssize_t j=0;j<a.size();++j)if(!std::isfinite(a.data()[j])||std::abs(a.data()[j])>1e100)throw std::invalid_argument("SRMP costs must be finite and bounded");};
    check(unary);
    std::vector<double> values(unary.data(),unary.data()+unary.size());
    std::vector<std::vector<int>> indices;
    std::vector<std::vector<double>> tables;
    for(size_t i=0;i<scopes.size();++i){
        const auto& s=scopes[i];const auto& c=costs[i];
        if(s.ndim()!=1||s.size()<2||s.size()>20)throw std::invalid_argument("Factor arity must be 2..20");
        size_t size=1;std::vector<int> idx;
        for(py::ssize_t j=0;j<s.size();++j){
            int v=s.data()[j];
            if(v<0||v>=n||std::find(idx.begin(),idx.end(),v)!=idx.end())throw std::invalid_argument("Invalid or duplicate factor index");
            idx.push_back(v);
            if(size>10000000/static_cast<size_t>(k))throw std::overflow_error("SRMP factor table too large");
            size*=k;
        }
        if(c.ndim()!=1||static_cast<size_t>(c.size())!=size)throw std::invalid_argument("Incorrect factor table length");
        if(size>20000000-total)throw std::overflow_error("SRMP cost table budget exceeded");
        total+=size;check(c);indices.push_back(std::move(idx));tables.emplace_back(c.data(),c.data()+size);
    }
    py::array_t<int> labels(n);auto* result=labels.mutable_data();double bound=0;
    if(indices.empty()){
        for(int i=0;i<n;++i){auto row=values.data()+static_cast<size_t>(i)*k;result[i]=static_cast<int>(std::min_element(row,row+k)-row);bound+=row[result[i]];}
    }else{
        py::gil_scoped_release release;
        Energy energy(n);
        for(int i=0;i<n;++i)energy.AddNode(k,values.data()+static_cast<size_t>(i)*k);
        for(size_t i=0;i<indices.size();++i)energy.AddFactor(static_cast<int>(indices[i].size()),indices[i].data(),tables[i].data());
        Energy::Options opts;opts.method=Energy::Options::SRMP;opts.iter_max=iterations;opts.eps=tolerance;opts.verbose=false;opts.print_times=false;opts.compute_solution_period=1;
        bound=energy.Solve(opts);
        for(int i=0;i<n;++i){result[i]=energy.GetSolution(i);if(result[i]<0||result[i]>=k)throw std::runtime_error("Invalid SRMP solution");}
    }
    if(!std::isfinite(bound))throw std::runtime_error("Nonfinite SRMP lower bound");
    return py::make_tuple(labels,bound);
}

// Bulk pairwise input: avoid constructing one Python scope/table per edge.
// The solver may update its cost buffers, so own independent mutable copies.
// 使用批量成对因子入口执行 SRMP。
//
// Args:
//     unary: 连续 (N, K) 一元代价。
//     edges: 连续 (M, 2) int32 边索引。
//     weights: 连续 (M,) 边权。
//     pairwise: 连续 (K, K) 共享代价。
//     iterations: 正整数迭代限制。
//     tolerance: 非负容差。
//
// Returns:
//     近似标签与能量下界。
//
// Raises:
//     std::invalid_argument: 输入形状、索引或选项无效时。
//     std::runtime_error: 原生求解失败时。
//     std::overflow_error: 稠密因子预算不足时。
//
// Notes:
//     复制独立可变缓冲区，避免逐边 Python 对象。
static py::tuple solve_pairwise(const Arr& unary,const Scope& edges,const Arr& weights,const Arr& pairwise,int iterations,double tolerance){
    if(unary.ndim()!=2||unary.shape(0)<1||unary.shape(0)>10000000||unary.shape(1)<2||unary.shape(1)>4096||
       edges.ndim()!=2||edges.shape(1)!=2||weights.ndim()!=1||weights.size()!=edges.shape(0)||
       pairwise.ndim()!=2||pairwise.shape(0)!=unary.shape(1)||pairwise.shape(1)!=unary.shape(1)||
       iterations<1||!std::isfinite(tolerance)||tolerance<0)
        throw std::invalid_argument("Invalid SRMP pairwise input");
    const int n=static_cast<int>(unary.shape(0)),k=static_cast<int>(unary.shape(1));
    const size_t m=static_cast<size_t>(edges.shape(0)),kk=static_cast<size_t>(k)*k;
    if(unary.size()>20000000||m>(20000000-static_cast<size_t>(unary.size()))/kk)
        throw std::overflow_error("SRMP dense factor budget exceeded");
    auto valid=[](double x){return std::isfinite(x)&&std::abs(x)<=1e100;};
    std::vector<double> values(unary.data(),unary.data()+unary.size());
    for(double x:values)if(!valid(x))throw std::invalid_argument("Invalid SRMP unary cost");
    std::vector<int> es(edges.data(),edges.data()+edges.size());
    std::vector<double> tables(m*kk);
    for(size_t i=0;i<m;++i){
        const int a=es[2*i],b=es[2*i+1];
        if(a<0||a>=n||b<0||b>=n||a==b)throw std::invalid_argument("Invalid SRMP edge indices");
        for(size_t j=0;j<kk;++j){
            const double x=weights.data()[i]*pairwise.data()[j];
            if(!valid(x))throw std::invalid_argument("Invalid SRMP weighted cost");
            tables[i*kk+j]=x;
        }
    }
    py::array_t<int> labels(n);
    auto* result=labels.mutable_data();
    double bound=0;
    {
        py::gil_scoped_release release;
        if(m==0){
            for(int i=0;i<n;++i){
                auto row=values.data()+static_cast<size_t>(i)*k;
                result[i]=static_cast<int>(std::min_element(row,row+k)-row);
                bound+=row[result[i]];
            }
        }else{
            Energy energy(n);
            for(int i=0;i<n;++i)energy.AddNode(k,values.data()+static_cast<size_t>(i)*k);
            for(size_t i=0;i<m;++i)energy.AddFactor(2,es.data()+2*i,tables.data()+i*kk);
            Energy::Options opts;opts.method=Energy::Options::SRMP;opts.iter_max=iterations;opts.eps=tolerance;
            opts.verbose=false;opts.print_times=false;opts.compute_solution_period=1;
            bound=energy.Solve(opts);
            for(int i=0;i<n;++i){
                result[i]=energy.GetSolution(i);
                if(result[i]<0||result[i]>=k)throw std::runtime_error("Invalid SRMP solution");
            }
        }
    }
    if(!std::isfinite(bound))throw std::runtime_error("Nonfinite SRMP lower bound");
    return py::make_tuple(labels,bound);
}
PYBIND11_MODULE(_srmp,m){
    m.doc()="SRMP 原生离散能量优化绑定，支持高阶因子与批量成对因子。";
    m.def("solve",&solve, py::arg("unary"), py::arg("scopes"), py::arg("costs"), py::arg("iterations"), py::arg("tolerance"), R"doc(构建稠密高阶因子并执行 SRMP。

Args:
    unary: 连续 (N, K) 一元代价。
    scopes: 各因子的零基 int32 节点索引。
    costs: 按索引轴顺序展平的因子代价。
    iterations: 正整数迭代上限。
    tolerance: 非负容差。

Returns:
    近似标签与能量下界。

Raises:
    ValueError: 输入形状、索引或选项无效时。
    RuntimeError: 原生求解失败时。
    OverflowError: 代价表超过预算时。

Notes:
    独立复制可变代价缓冲区。)doc");m.def("solve_pairwise",&solve_pairwise, py::arg("unary"), py::arg("edges"), py::arg("weights"), py::arg("pairwise"), py::arg("iterations"), py::arg("tolerance"), R"doc(使用批量成对因子入口执行 SRMP。

Args:
    unary: 连续 (N, K) 一元代价。
    edges: 连续 (M, 2) int32 边索引。
    weights: 连续 (M,) 边权。
    pairwise: 连续 (K, K) 共享代价。
    iterations: 正整数迭代限制。
    tolerance: 非负容差。

Returns:
    近似标签与能量下界。

Raises:
    ValueError: 输入形状、索引或选项无效时。
    RuntimeError: 原生求解失败时。
    OverflowError: 稠密因子预算不足时。

Notes:
    复制独立可变缓冲区，避免逐边 Python 对象。)doc");}

